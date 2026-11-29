"""Submit a job file to the materials-framework compute server (via the SSH tunnel on :8300)."""
import json, pathlib, sys
from compute_interface import ComputeServerClient

URL = "http://127.0.0.1:8300"
TOKEN = (pathlib.Path.home() / ".config/msen660/mf.token").read_text().strip()


def run(path, timeout_s=3600, **variables):
    with ComputeServerClient(URL, TOKEN) as tool:
        return tool.run(pathlib.Path(path).read_text(), variables=variables, timeout_s=timeout_s)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], timeout_s=1800), indent=1, default=str))
