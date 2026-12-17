"""Start the local SAM3.1 service used by the Waypoint controller."""
import argparse
import os

import uvicorn

from skillfactory.tools.sam31_backend import Sam31Backend
from skillfactory.tools.server import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['serve-sam31'])
    parser.add_argument('--port', type=int, default=18768)
    parser.add_argument('--device', default=os.environ.get('CAP_SAM31_DEVICE', 'cuda:0'))
    args = parser.parse_args()
    app = create_app(backend_factory=lambda: Sam31Backend(device=args.device), warmup=True)
    uvicorn.run(app, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
