# Phone benchmark

Run the finalist ONNX models in a phone browser with ONNX Runtime Web.

## 1. Export a finalist

```python
import torch
from student_search.search_space import StudentConfig, build_model

config = StudentConfig(depth=3, channels=(32, 64, 128), kernel=3, op="dw", se=True)
model = build_model(config, num_classes=10)
model.load_state_dict(torch.load("finalist.pt", map_location="cpu", weights_only=True))
model.eval()
torch.onnx.export(
    model,
    torch.zeros(1, 3, 32, 32),
    "finalist.onnx",
    opset_version=17,
    input_names=["input"],
    output_names=["logits"],
)
```

## 2. Serve the page from the laptop

```bash
cd src/experiments/student_search/phone_bench
python3 -m http.server 8000
```

## 3. Open it on the phone

Find the laptop's LAN IP:

```bash
hostname -I
```

Open `http://<laptop-ip>:8000/bench.html` on the phone, choose the `.onnx` file,
and press **Run benchmark**.

If the phone cannot reach the laptop, use the laptop's Wi-Fi hotspot or USB
tethering. Client isolation on campus Wi-Fi blocks phone-to-laptop HTTP.

## 4. Record

Copy the JSON result. Run three sessions per model, with the screen on, battery
saver off, and no other apps in the foreground. Report the median of the three
session medians and the worst p95.

**Label in the paper:** “phone browser, ONNX Runtime Web 1.20.1/WASM, 1 thread,
batch 1, 20 warm-ups, 200 timed runs, median/p95.”

Do not describe this as a native mobile app or as Raspberry Pi latency. It is a
real phone measurement with a browser runtime; say so.
