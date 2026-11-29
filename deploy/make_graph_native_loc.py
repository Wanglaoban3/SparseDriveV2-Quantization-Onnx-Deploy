# -*- coding: utf-8 -*-
"""Rewire DFA Pg loc input to its native [bs,cams,A,pts,2] layout.

The production graph currently does Transpose(perm=[0,2,3,1,4]) followed by
Reshape for every DFA site.  The native-loc plugin indexes the producer tensor
directly, so both layout nodes become dead and are removed.
"""
import argparse
import json
from pathlib import Path

import onnx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    model = onnx.load(str(args.src))
    model = onnx.shape_inference.infer_shapes(
        model, check_type=False, strict_mode=False)
    graph = model.graph
    before_io = [x.SerializeToString() for x in list(graph.input) + list(graph.output)]
    producer = {out: node for node in graph.node for out in node.output if out}
    value_info = {x.name: x for x in list(graph.value_info) +
                  list(graph.input) + list(graph.output)}

    def shape(name):
        vi = value_info.get(name)
        if vi is None:
            return None
        return [d.dim_value if d.HasField("dim_value") else d.dim_param
                for d in vi.type.tensor_type.shape.dim]

    sites = []
    remove_names = set()
    for node in list(graph.node):
        if node.op_type != "DeformableAggregationPg":
            continue
        reshape = producer.get(node.input[3])
        if reshape is None or reshape.op_type != "Reshape":
            raise RuntimeError(f"unexpected loc producer for {node.name}")
        transpose = producer.get(reshape.input[0])
        if transpose is None or transpose.op_type != "Transpose":
            raise RuntimeError(f"unexpected loc upstream for {node.name}")
        perm = list(next(a.ints for a in transpose.attribute if a.name == "perm"))
        if perm != [0, 2, 3, 1, 4]:
            raise RuntimeError(f"unexpected loc perm for {node.name}: {perm}")
        native = transpose.input[0]
        native_shape = shape(native)
        transposed_shape = shape(transpose.output[0])
        if native_shape is None or transposed_shape is None:
            raise RuntimeError(f"missing inferred loc shape for {node.name}")
        if (len(native_shape) != 5 or len(transposed_shape) != 5 or
                native_shape[0] != transposed_shape[0] or
                native_shape[1] != transposed_shape[3] or
                native_shape[2] != transposed_shape[1] or
                native_shape[3] != transposed_shape[2] or
                native_shape[4] != 2):
            raise RuntimeError(
                f"unexpected loc shapes for {node.name}: "
                f"{native_shape} -> {transposed_shape}")
        node.input[3] = native
        remove_names.update([reshape.name, transpose.name])
        sites.append({"dfa": node.name, "old_loc": reshape.output[0],
                      "native_loc": native, "native_shape": native_shape,
                      "removed_nodes": [transpose.name, reshape.name]})

    if len(sites) != 3:
        raise RuntimeError(f"expected 3 Pg nodes, found {len(sites)}")

    # Structural deletion is deliberately last: protobuf node proxies obtained
    # before del/extend can otherwise become stale.
    actually_removed = []
    while True:
        consumers = {}
        for node in graph.node:
            for name in node.input:
                consumers[name] = consumers.get(name, 0) + 1
        kept = []
        removed_this_pass = []
        for node in graph.node:
            if node.name in remove_names and all(
                    consumers.get(out, 0) == 0 for out in node.output):
                removed_this_pass.append(node.name)
            else:
                kept.append(node)
        if not removed_this_pass:
            break
        actually_removed.extend(removed_this_pass)
        del graph.node[:]
        graph.node.extend(kept)

    if before_io != [x.SerializeToString() for x in list(graph.input) + list(graph.output)]:
        raise RuntimeError("public IO changed")
    onnx.checker.check_model(model, False)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {"src": str(args.src), "dst": str(args.dst), "sites": sites,
              "removed_nodes": actually_removed,
              "public_io_unchanged": True}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
