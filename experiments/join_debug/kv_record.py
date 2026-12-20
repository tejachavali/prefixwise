"""Record an engine's raw KV-event stream (ZMQ PUB) with receive times, for offline replay.

python kv_record.py tcp://127.0.0.1:5557 out.jsonl   (runs until killed)
Each line: {"t": receive time, "frames": [base64 of each multipart frame]}.
"""
import base64, json, sys, time

import zmq

endpoint, out = sys.argv[1], sys.argv[2]
sub = zmq.Context.instance().socket(zmq.SUB)
sub.setsockopt(zmq.SUBSCRIBE, b"")
sub.setsockopt(zmq.RCVHWM, 0)  # never drop: this is the ground truth
sub.connect(endpoint)
with open(out, "a") as f:
    while True:
        frames = sub.recv_multipart()
        f.write(json.dumps({"t": time.time(), "frames": [base64.b64encode(x).decode() for x in frames]}) + "\n")
        f.flush()
