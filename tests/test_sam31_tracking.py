import base64

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from skillfactory.tools.sam31 import MODEL_ID, TRACKING_ENDPOINT, Sam31Client
from skillfactory.tools.segmentation import ToolError, decode_png, encode_jpeg, encode_png
from skillfactory.tools.server import create_app


class Backend:
    def start_tracking(self, rgb, masks):
        return {'frame': 0, 'masks': masks}

    def update_tracking(self, state, frame_index, rgb):
        assert frame_index == state['frame'] + 1
        state['frame'] = frame_index
        return {key: {'mask': np.roll(mask, frame_index, axis=1), 'score': .9}
                for key, mask in state['masks'].items()}


@pytest.fixture
def inputs():
    rgb = np.zeros((16, 20, 3), dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[3:10, 4:11] = True
    return rgb, mask


def test_tracking_session_validates_order_and_releases_capacity(inputs):
    rgb, mask = inputs
    app = create_app(backend_factory=Backend, max_tracking_sessions=1)
    image = base64.b64encode(encode_jpeg(rgb)).decode('ascii')
    seed = {'id': 'obj', 'mask_png': base64.b64encode(encode_png(255 * mask.astype('uint8'))).decode('ascii')}
    with TestClient(app) as http:
        client = Sam31Client(str(http.base_url), transport=http._transport)
        health = http.get('/health').json()
        assert health['model'] == MODEL_ID and health['video_tracking_available']
        duplicate = http.post(TRACKING_ENDPOINT, json={'image_jpeg': image, 'seed_masks': [seed, seed]})
        assert duplicate.status_code == 422
        track = client.start_tracking(rgb, {'obj': mask})
        path = f'{TRACKING_ENDPOINT}/{track.id}/frame'
        bad_shape = base64.b64encode(encode_jpeg(rgb[:-1])).decode('ascii')
        assert http.post(path, json={'image_jpeg': bad_shape, 'frame_index': 1}).status_code == 422
        assert http.post(path, json={'image_jpeg': image, 'frame_index': 2}).status_code == 409
        with pytest.raises(ToolError, match='sessions are in use'):
            client.start_tracking(rgb, {'obj': mask})
        for index in (1, 2):
            np.testing.assert_array_equal(track.update(rgb)['obj']['mask'], np.roll(mask, index, axis=1))
            assert track.frame_index == index
        track.close()
        track.close()
        assert http.post(path, json={'image_jpeg': image, 'frame_index': 3}).status_code == 404
        next_session = client.start_tracking(rgb, {'obj': mask})
        next_session.close()


@pytest.mark.parametrize('bits', [1, 8])
def test_mask_png_is_lossless_for_new_and_legacy_sessions(inputs, bits):
    rgb, mask = inputs
    # A non-byte-aligned width checks row padding in the 1-bit format.
    image = base64.b64encode(encode_jpeg(rgb)).decode('ascii')
    seed = base64.b64encode(encode_png(mask.astype('uint8') * 255)).decode('ascii')
    request = {'image_jpeg': image, 'seed_masks': [{'id': 'obj', 'mask_png': seed}]}
    if bits == 1:
        request['bilevel_masks'] = True
    with TestClient(create_app(backend_factory=Backend)) as http:
        session = http.post(TRACKING_ENDPOINT, json=request).json()['session_id']
        result = http.post(f'{TRACKING_ENDPOINT}/{session}/frame', json={'image_jpeg': image, 'frame_index': 1})
        decoded, raw = decode_png(result.json()['objects'][0]['mask_png'], mask=True)
        assert raw[24] == bits  # PNG IHDR bit depth
        assert decoded.dtype == bool
        np.testing.assert_array_equal(decoded, np.roll(mask, 1, axis=1))


def test_grayscale_mask_must_still_be_binary():
    data = encode_png(np.array([[0, 127, 255]], dtype=np.uint8))
    with pytest.raises(ValueError, match='only 0 and 255'):
        decode_png(base64.b64encode(data).decode('ascii'), mask=True)


def test_client_closes_session_on_invalid_capture_identity(inputs):
    rgb, mask = inputs
    app = create_app(backend_factory=Backend)
    with TestClient(app) as http:
        def respond(request):
            response = http.request(request.method, request.url.path, content=request.read(),
                                    headers=request.headers)
            if request.url.path.endswith('/frame') and response.is_success:
                return httpx.Response(response.status_code, json={**response.json(), 'image_sha256': 'wrong'})
            return response

        client = Sam31Client(str(http.base_url), transport=httpx.MockTransport(respond))
        track = client.start_tracking(rgb, {'obj': mask})
        with pytest.raises(ToolError, match='Tracking response model, frame, image or schema does not match'):
            track.update(rgb)
        assert track.closed and track.frame_index == 0


def test_model_failure_closes_state(inputs):
    rgb, mask = inputs

    class BrokenBackend(Backend):
        def update_tracking(self, state, frame_index, rgb):
            raise RuntimeError('model failure')

    app = create_app(backend_factory=BrokenBackend, max_tracking_sessions=1)
    with TestClient(app) as http:
        client = Sam31Client(str(http.base_url), transport=http._transport)
        track = client.start_tracking(rgb, {'obj': mask})
        with pytest.raises(ToolError, match='session was closed'):
            track.update(rgb)
        assert track.closed
        replacement = client.start_tracking(rgb, {'obj': mask})
        replacement.close()
