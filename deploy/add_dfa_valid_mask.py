# -*- coding: utf-8 -*-
"""Expose the existing DFA projection-validity mask to the Pg plugin.

The plugin still accepts the legacy five inputs and runs the dense plan.  With
the optional sixth bool input [bs, A, cams*levels*pts], phase A skips logits
that are already -inf in the exported graph, preserving the exact softmax
denominator and entry counts while avoiding most of the 98 MB logits read.
The compact Where condition is explicitly expanded across its broadcast level
axis before the plugin boundary.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def const_value(graph, producer, name, depth=0):
    if depth > 4:
        return None
    for init in graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    node = producer.get(name)
    if node is None:
        return None
    if node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value":
                return numpy_helper.to_array(attr.t)
    if node.op_type == "Concat":
        parts = [const_value(graph, producer, x, depth + 1) for x in node.input]
        if all(x is not None for x in parts):
            return np.concatenate([np.asarray(x).ravel() for x in parts])
    if node.op_type == "Transpose":
        return const_value(graph, producer, node.input[0], depth + 1)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--compact", action="store_true",
                    help="pass [bs,A,cams,pts] invalid mask; plugin indexes it directly")
    args = ap.parse_args()
    model = onnx.load(str(args.src))
    # Reshape targets keep the camera axis symbolic (-1).  ONNX shape inference
    # resolves it from the upstream loc tensor (3 for all three production DFA
    # sites); reading the raw target alone would produce a negative ISP.
    model = onnx.shape_inference.infer_shapes(
        model, check_type=False, strict_mode=False)
    graph = model.graph
    before_io = [x.SerializeToString() for x in list(graph.input) + list(graph.output)]
    value_info = {x.name: x for x in list(graph.value_info) +
                  list(graph.input) + list(graph.output)}
    producer = {out: node for node in graph.node for out in node.output if out}
    sites = []
    init_additions = []
    node_additions = []
    plugin_names = []
    for node in list(graph.node):
        if node.op_type != "DeformableAggregationPg":
            continue
        logits = node.input[4]
        reshape = producer.get(logits)
        if reshape is None or reshape.op_type != "Reshape":
            raise RuntimeError(f"unexpected logits producer for {node.name}")
        where = producer.get(reshape.input[0])
        if where is None or where.op_type != "Where":
            raise RuntimeError(f"unexpected mask producer for {node.name}")
        target = const_value(graph, producer, reshape.input[1])
        if target is None or len(target) != 4:
            raise RuntimeError(f"cannot read logits reshape for {node.name}")
        bs, anchors, _, groups = map(int, target)
        loc_reshape = producer.get(node.input[3])
        if loc_reshape is None or loc_reshape.op_type != "Reshape":
            raise RuntimeError(f"unexpected loc producer for {node.name}")
        loc_target = const_value(graph, producer, loc_reshape.input[1])
        if loc_target is None or len(loc_target) != 4:
            raise RuntimeError(f"cannot read loc reshape for {node.name}")
        rows = int(loc_target[1])
        loc_vi = value_info.get(node.input[3])
        if loc_vi is None:
            raise RuntimeError(f"shape inference missing loc for {node.name}")
        loc_shape = [d.dim_value if d.HasField("dim_value") else d.dim_param
                     for d in loc_vi.type.tensor_type.shape.dim]
        if len(loc_shape) != 4 or loc_shape[0] != bs or loc_shape[1] != rows:
            raise RuntimeError(f"unexpected inferred loc shape for {node.name}: {loc_shape}")
        cams = int(loc_shape[2])
        if cams <= 0 or loc_shape[3] != 2:
            raise RuntimeError(f"unresolved loc shape for {node.name}: {loc_shape}")
        ss_init = next((x for x in graph.initializer if x.name == node.input[1]), None)
        if ss_init is None or len(ss_init.dims) != 2:
            raise RuntimeError(f"cannot read spatial shape for {node.name}")
        levels = int(ss_init.dims[0])
        if rows % anchors:
            raise RuntimeError(f"rows % anchors != 0 for {node.name}")
        pts = rows // anchors
        isp = cams * levels * pts
        cond_vi = value_info.get(where.input[0])
        if cond_vi is None:
            raise RuntimeError(f"shape inference missing mask condition for {node.name}")
        cond_shape = [d.dim_value if d.HasField("dim_value") else d.dim_param
                      for d in cond_vi.type.tensor_type.shape.dim]
        expected_cond = [bs, anchors, cams, 1, pts, 1]
        if cond_shape != expected_cond:
            raise RuntimeError(
                f"unexpected mask condition shape for {node.name}: "
                f"{cond_shape} != {expected_cond}")
        mask_name = node.name + "_valid_mask"
        shape_name = mask_name + "_shape"
        # Where is emitted as Where(invalid_condition, -inf, logits): true means
        # INVALID.  Compact mode passes that condition through unchanged and
        # lets the plugin invert/index it.  Full mode materializes a valid mask.
        if args.compact:
            mask_shape = [bs, anchors, cams, pts]
            init_additions.append(numpy_helper.from_array(
                np.asarray(mask_shape, dtype=np.int64), name=shape_name))
            node_additions.append(helper.make_node(
                "Reshape", [where.input[0], shape_name], [mask_name],
                name=mask_name + "_reshape"))
            plugin_names.append(node.name)
            sites.append({"dfa": node.name, "logits": logits,
                          "mask_source": where.input[0],
                          "mask_source_semantics": "invalid",
                          "mask_source_shape": cond_shape, "mask": mask_name,
                          "loc_shape": loc_shape, "shape": mask_shape})
        else:
            compact_name = mask_name + "_compact"
            expanded_name = mask_name + "_expanded"
            expand_shape_name = expanded_name + "_shape"
            expanded_shape = [bs, anchors, cams, levels, pts, 1]
            mask_shape = [bs, anchors, isp]
            init_additions.append(numpy_helper.from_array(
                np.asarray(expanded_shape, dtype=np.int64), name=expand_shape_name))
            init_additions.append(numpy_helper.from_array(
                np.asarray(mask_shape, dtype=np.int64), name=shape_name))
            node_additions.append(helper.make_node(
                "Not", [where.input[0]], [compact_name], name=compact_name + "_not"))
            node_additions.append(helper.make_node(
                "Expand", [compact_name, expand_shape_name], [expanded_name],
                name=expanded_name + "_expand"))
            node_additions.append(helper.make_node(
                "Reshape", [expanded_name, shape_name], [mask_name],
                name=mask_name + "_reshape"))
            plugin_names.extend([node.name, node.name, node.name])
            sites.append({"dfa": node.name, "logits": logits,
                          "mask_source": where.input[0],
                          "mask_source_semantics": "invalid",
                          "mask_source_shape": cond_shape,
                          "compact_valid_mask": compact_name, "mask": mask_name,
                          "expanded_mask": expanded_name, "loc_shape": loc_shape,
                          "shape": mask_shape, "expanded_shape": expanded_shape})
        node.input.append(mask_name)
    if len(sites) != 3:
        raise RuntimeError(f"expected 3 Pg nodes, found {len(sites)}")
    graph.initializer.extend(init_additions)
    # Insert each tiny mask-production node immediately before its consumer.
    # A global topo-sort would gratuitously reorder independent nodes and
    # confound both TRT tactic selection and engine A/B measurements.
    for add, plugin_name in zip(node_additions, plugin_names):
        idx = next(i for i, n in enumerate(graph.node) if n.name == plugin_name)
        graph.node.insert(idx, add)
    existing = {x.name for x in graph.value_info}
    for site in sites:
        if site["mask"] not in existing:
            graph.value_info.append(helper.make_tensor_value_info(
                site["mask"], TensorProto.BOOL, site["shape"]))
    if before_io != [x.SerializeToString() for x in list(graph.input) + list(graph.output)]:
        raise RuntimeError("public IO changed")
    # Validate the newly inserted broadcast/reshape volumes and persist inferred
    # shapes for the TRT parser.
    model = onnx.shape_inference.infer_shapes(
        model, check_type=False, strict_mode=False)
    onnx.checker.check_model(model, False)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {"src": str(args.src), "dst": str(args.dst), "sites": sites,
              "mode": "compact_invalid" if args.compact else "full_valid",
              "public_io_unchanged": True,
              "added_initializers": len(init_additions),
              "added_nodes": len(node_additions)}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
