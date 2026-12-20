"""Write every vLLM KV-event message from a ZMQ publisher to a file.

    python kv_sub.py tcp://127.0.0.1:5557 kv_events.bin

Record format, repeated: u32 frame count, then per frame u32 length + bytes
(vLLM sends topic, 8-byte big-endian sequence number, msgpack KVEventBatch).
Stops on SIGTERM/SIGINT and prints message count and sequence gaps.
"""

import json
import signal
import struct
import sys

import zmq


def main(endpoint, path):
    sock = zmq.Context().socket(zmq.SUB)
    sock.setsockopt(zmq.RCVHWM, 0)  # never drop on our side
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.connect(endpoint)
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.append(1))
    count = gaps = 0
    last = None
    with open(path, "wb") as f:
        while not stop:
            if not sock.poll(500):
                continue
            frames = sock.recv_multipart()
            f.write(struct.pack("<I", len(frames)))
            for frame in frames:
                f.write(struct.pack("<I", len(frame)) + frame)
            count += 1
            if len(frames) == 3 and len(frames[1]) == 8:
                seq = int.from_bytes(frames[1], "big")
                gaps += last is not None and seq != last + 1
                last = seq
    print(json.dumps({"messages": count, "sequence_gaps": gaps, "last_seq": last}))


if __name__ == "__main__":
    main(*sys.argv[1:3])
