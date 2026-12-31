"""Build a synthetic ONNX graph to verify the mobile bridge without sharing weights."""
from pathlib import Path
from onnx import TensorProto, helper as h, save

def data(name, dims):
    return h.make_tensor_value_info(name, TensorProto.FLOAT, dims)

inputs = [data("input_1", [1, 8, 4, 1024])]
outputs = [data("Identity", [1, 8, 16, 1024])]
nodes = [h.make_node("Concat", ["input_1"]*4, ["Identity"], axis=2)]
for i in range(1, 29):
    a, b = f"input_{i+1}", f"Identity_{i}"
    inputs.append(data(a, [1, 32]))
    outputs.append(data(b, [1, 32]))
    nodes.append(h.make_node("Identity", [a], [b]))
model = h.make_model(h.make_graph(nodes, "test", inputs, outputs),
                     ir_version=9, opset_imports=[h.make_opsetid("", 17)])
path = Path("app/src/debug/assets/mss-model.onnx")
path.parent.mkdir(parents=True, exist_ok=True)
save(model, str(path))
