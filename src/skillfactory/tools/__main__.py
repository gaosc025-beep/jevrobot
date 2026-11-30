"""Start the local SAM3 service used by the Waypoint controller."""
import argparse
import os

import uvicorn

from skillfactory.tools.sam3_backend import Sam3Backend
from skillfactory.tools.server import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['serve-sam3'])
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--device', default=os.environ.get('CAP_SAM3_DEVICE', 'cuda:0'))
    args = parser.parse_args()
    app = create_app(backend_factory=lambda: Sam3Backend(device=args.device), warmup=True)
    uvicorn.run(app, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
