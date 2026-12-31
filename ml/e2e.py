"""Send held-out images through gateway -> Kafka -> worker -> Kafka -> gateway and check the answers."""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:3000/detections"


def post(data, mime="image/png"):
    b = "xxBOUNDARYxx"
    body = (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="i"\r\n'
            f"Content-Type: {mime}\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    r = urllib.request.Request(URL, body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    return json.load(urllib.request.urlopen(r, timeout=10))


def wait(job_id, limit=20):
    end = time.time() + limit
    while time.time() < end:
        job = json.load(urllib.request.urlopen(f"{URL}/{job_id}", timeout=5))
        if job["status"] != "pending":
            return job
        time.sleep(0.02)
    raise TimeoutError(job_id)


if __name__ == "__main__":
    from detector import OnnxDetector
    import cv2
    local = OnnxDetector()
    files = sorted(Path("data/images/test").glob("*.png"))[:50]
    ids = [post(f.read_bytes())["id"] for f in files]
    jobs = [wait(i) for i in ids]
    assert all(j["status"] == "done" for j in jobs)
    match = sum([d["label"] for d in j["detections"]] == [d.label for d in local.detect(cv2.imread(str(f)))]
                for j, f in zip(jobs, files))
    print(f"{len(jobs)} images processed, {match} match local inference")
    assert match == len(files)
    assert wait(post(b"broken")["id"])["status"] == "failed"
    for bad, code in ((lambda: post(b"x", "text/plain"), 400), (lambda: urllib.request.urlopen(f"{URL}/none"), 404)):
        try:
            bad()
            raise AssertionError(f"expected {code}")
        except urllib.error.HTTPError as e:
            assert e.code == code
    print("bad image, wrong type and unknown id handled correctly")
