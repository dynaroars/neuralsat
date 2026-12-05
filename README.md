# Specification samples

Images, shapes, class labels, domain bounds, anchors, and reference boxes are supplied by the caller.

## L∞ local robustness

```python
import neuralsat as ns

classifier = ns.Network.from_onnx(
    "/path/to/network/classifier.onnx",
    inputs={"image": image.shape},
)

x = ns.Tensor("x", shape=image.shape)
scores = classifier(x)

lower = (image - epsilon).clamp(0, 1)
upper = (image + epsilon).clamp(0, 1)
competitors = ns.Concat(scores[0, :label], scores[0, label + 1:])

solver = ns.Solver(timeout=300)
solver.add(ns.In(x, ns.Box(lower, upper)))
solver.add(ns.Any(competitors >= scores[0, label]))

status = solver.check()
```

## GR — global robustness

```python
import neuralsat as ns

classifier = ns.Network.from_onnx(
    "/path/to/network/classifier.onnx",
    inputs={"image": input_shape},
)

x = ns.Tensor("x", shape=input_shape)
y = ns.Tensor("y", shape=input_shape)
domain = ns.Box(lower, upper)

G = ns.GlobalRobustness(
    classifier(x), classifier(y), source=source_class, destination=destination_class,
)

solver = ns.Solver(timeout=300)
solver.add(ns.In(x, domain), ns.In(y, domain))
solver.add(ns.All(ns.Abs(x - y) <= epsilon))

# Stop when the global upper bound is strictly below the target.
solver.optimize(G, target=1.0)
upper_bound = solver.upperbound
```

## GR with explicit constraints

```python
import neuralsat as ns

classifier = ns.Network.from_onnx(
    "/path/to/network/classifier.onnx",
    inputs={"image": input_shape},
)

x = ns.Tensor("x", shape=input_shape)
y = ns.Tensor("y", shape=input_shape)
scores_x, scores_y = classifier(x), classifier(y)

# Three classes, with source class 0 and destination class 2.
margin = ns.Min(
    scores_x[0, 0] - scores_x[0, 1],
    scores_x[0, 0] - scores_x[0, 2],
)

solver = ns.Solver(timeout=300)
domain = ns.Box(lower, upper)
solver.add(ns.In(x, domain), ns.In(y, domain))
solver.add(ns.All(ns.Abs(x - y) <= epsilon))
solver.add(margin >= 0)
solver.add(scores_y[0, 2] >= scores_y[0, 0])
solver.add(scores_y[0, 2] >= scores_y[0, 1])

solver.optimize(margin, target=1.0)
# GR assigns zero when no source-to-destination transition is feasible.
upper_bound = solver.upperbound.clamp(min=0)
```

## OD — object detection

```python
import neuralsat as ns

detector = ns.Network.from_onnx(
    "/path/to/network/detector.onnx",
    inputs={"image": image.shape},
)

x = ns.Tensor("x", shape=image.shape)
offsets, scores = detector(x)

lower = (image - epsilon).clamp(0, 1)
upper = (image + epsilon).clamp(0, 1)

# Include every highest-score candidate, including ties.
score_differences = scores[0, :, None] - scores[0, None, :]
wins = ns.All(score_differences >= 0, axis=-1)

# Use decoder offsets, center/size anchors, and an xyxy reference box.
margin = ns.DecoderIoUMargin(
    offsets[0], anchors=anchors, reference_box=reference_box, threshold=0.5,
)

solver = ns.Solver(timeout=300)
solver.add(ns.In(x, ns.Box(lower, upper)))
solver.add(ns.Any(ns.And(wins, margin < 0)))

status = solver.check()
```

## SR — structural robustness under brightness and contrast changes

```python
import neuralsat as ns

classifier = ns.Network.from_onnx(
    "/path/to/network/classifier.onnx",
    inputs={"image": image.shape},
)

gain = ns.Tensor("gain", shape=())
offset = ns.Tensor("offset", shape=())
transformed = ns.Clip(gain * image + offset, lower=0, upper=1)
scores = classifier(transformed)
competitors = ns.Concat(scores[0, :label], scores[0, label + 1:])

solver = ns.Solver(timeout=300)
solver.add(gain >= 0.9, gain <= 1.1)
solver.add(offset >= -0.02, offset <= 0.02)
solver.add(ns.Any(competitors >= scores[0, label]))

status = solver.check()
```
