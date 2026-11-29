# -*- coding: utf-8 -*-
"""Pass four channels-last DFA feature levels directly to Pg.

Production first transposes each [bs,cams,C,H*W] level to
[bs,cams,H*W,C], then Concat/Cast merges them.  The native-feature plugin keeps
the four level pointers separately, preserving vectorized channel loads while
removing the Concat/Cast layout nodes.
"""
import argparse
import json
from pathlib import Path

import onnx
from onnx import TensorProto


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

    sites = []
    remove_names = set()
    for node in list(graph.node):
        if node.op_type != "DeformableAggregationPg":
            continue
        if len(node.input) != 5:
            raise RuntimeError(f"expected 5-input Pg for {node.name}, got {len(node.input)}")
        cur = producer.get(node.input[0])
        chain = []
        while cur is not None and cur.op_type in ("Cast", "Concat"):
            chain.append(cur.name)
            if cur.op_type == "Cast":
                to = next((a.i for a in cur.attribute if a.name == "to"), None)
                if to != TensorProto.FLOAT:
                    raise RuntimeError(f"unexpected feature Cast target for {node.name}: {to}")
            if cur.op_type == "Concat":
                break
            cur = producer.get(cur.input[0])
        if cur is None or cur.op_type != "Concat" or len(cur.input) != 4:
            raise RuntimeError(f"unexpected feature producer chain for {node.name}: {chain}")
        axis = next((a.i for a in cur.attribute if a.name == "axis"), None)
        if axis != -2:
            raise RuntimeError(f"unexpected feature Concat axis for {node.name}: {axis}")
        parts = list(cur.input)
        for name in parts:
            tr = producer.get(name)
            if tr is None or tr.op_type != "Transpose":
                raise RuntimeError(f"feature level is not Transpose output for {node.name}: {name}")
            perm = list(next(a.ints for a in tr.attribute if a.name == "perm"))
            if perm != [0, 1, 3, 2]:
                raise RuntimeError(f"unexpected feature perm for {node.name}: {perm}")
            vi = value_info.get(name)
            if vi is None or vi.type.tensor_type.elem_type not in (
                    TensorProto.FLOAT, TensorProto.FLOAT16):
                raise RuntimeError(f"unsupported feature dtype for {node.name}: {name}")
        node.input[:] = parts + list(node.input[1:])
        remove_names.update(chain)
        sites.append({"dfa": node.name, "old_feat": cur.output[0],
                      "levels": parts, "removed_candidates": chain})

    if len(sites) != 3:
        raise RuntimeError(f"expected 3 Pg nodes, found {len(sites)}")

    actually_removed = []
    while True:
        consumers = {}
        for node in graph.node:
            for name in node.input:
                consumers[name] = consumers.get(name, 0) + 1
        kept, removed = [], []
        for node in graph.node:
            if node.name in remove_names and all(
                    consumers.get(out, 0) == 0 for out in node.output):
                removed.append(node.name)
            else:
                kept.append(node)
        if not removed:
            break
        actually_removed.extend(removed)
        del graph.node[:]
        graph.node.extend(kept)

    if before_io != [x.SerializeToString() for x in list(graph.input) + list(graph.output)]:
        raise RuntimeError("public IO changed")
    onnx.checker.check_model(model, False)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {"src": str(args.src), "dst": str(args.dst), "sites": sites,
              "removed_nodes": actually_removed, "public_io_unchanged": True}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
