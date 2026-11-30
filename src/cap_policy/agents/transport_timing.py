"""Measure client-side connection and upload work using the HTTPX trace hook."""
import time

_OPERATIONS = {
    'connect_tcp', 'connect_unix_socket', 'start_tls', 'retry',
    'send_request_headers', 'send_request_body',
}


class TransportTiming:
    def __init__(self, started):
        self.started = started
        self.pending = {}
        self.spans = []

    def trace(self, event, info):
        operation, _, state = event.rpartition('.')
        phase = operation.rsplit('.', 1)[-1]
        # The response wait for an HTTP CONNECT tunnel is part of connection setup.
        proxy_tunnel = phase == 'receive_response_headers' and (
            operation in self.pending or getattr(info.get('request'), 'method', None) == b'CONNECT')
        if phase not in _OPERATIONS and not proxy_tunnel:
            return
        now = time.monotonic() - self.started
        if state == 'started':
            self.pending[operation] = now
        elif operation in self.pending:
            self.spans.append([self.pending.pop(operation), now])

    async def async_trace(self, event, info):
        self.trace(event, info)
