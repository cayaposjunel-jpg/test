"""Read job.json and print the matrix for the render jobs."""
import json
import os

here = os.path.dirname(os.path.abspath(__file__))
job = json.load(open(os.path.join(here, "job.json")))
parts = 9 if job["mode"] == "smoke" else job["parts"]
with open(os.environ["GITHUB_OUTPUT"], "a") as out:
    out.write("matrix=%s\n" % json.dumps({"part": list(range(parts))}))
    out.write("mode=%s\n" % job["mode"])
    out.write("parts=%d\n" % parts)
    out.write("scale=%d\n" % job["scale"])
    out.write("samples=%d\n" % job["samples"])
