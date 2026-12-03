import importlib.util
import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from pathlib import Path


class DemoTests(unittest.TestCase):
    def test_app_module_exists(self):
        self.assertIsNotNone(importlib.util.find_spec('app'))

    def test_landing_page_and_validation_without_models(self):
        from app import create_app
        with tempfile.TemporaryDirectory() as directory:
            client = create_app(Path(directory)).test_client()
            self.assertEqual(client.get('/').status_code, 200)
            self.assertEqual(client.get('/api/health').json['ready'], False)
            for values in [{'severity': '9'}, {'severity': 'bad'}, {'corruption': 'other'}, {'sample': '../secret'}]:
                response = client.post('/api/predict', data=values)
                self.assertEqual(response.status_code, 400)
                self.assertIn('error', response.json)
            response = client.post('/api/predict', data={
                'image': (io.BytesIO(b'not an image'), 'fake.png')}, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 400)
            self.assertEqual(client.get('/api/results').status_code, 503)
            self.assertEqual(client.get('/samples/99').status_code, 404)


    def test_repeated_gallery_requests_reuse_inference(self):
        import app
        client = app.create_app().test_client()
        request = {'sample': '14', 'corruption': 'noise', 'severity': '2'}
        with patch('app.hog_features', wraps=app.hog_features) as features:
            first = client.post('/api/predict', data=request)
            second = client.post('/api/predict', data=request)
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.json, second.json)
            self.assertEqual(features.call_count, 1)
            changed = client.post('/api/predict', data={**request, 'severity': '3'})
            self.assertEqual(changed.status_code, 200)
            self.assertNotEqual(first.json['transformed'], changed.json['transformed'])
            self.assertEqual(features.call_count, 2)

    def test_uploaded_images_are_processed_for_each_request(self):
        import app
        client = app.create_app().test_client()
        sample = (Path(app.__file__).parent / 'artifacts/samples/14.png').read_bytes()
        with patch('app.hog_features', wraps=app.hog_features) as features:
            responses = []
            for _ in range(2):
                response = client.post('/api/predict', data={
                    'image': (io.BytesIO(sample), 'stop.png'),
                    'corruption': 'noise', 'severity': '1',
                }, content_type='multipart/form-data')
                self.assertEqual(response.status_code, 200)
                self.assertIsNone(response.json['true_class'])
                responses.append(response.json)
            self.assertEqual(responses[0], responses[1])
            self.assertEqual(features.call_count, 2)

    def test_concurrent_gallery_requests_share_one_prediction(self):
        import app
        application = app.create_app()

        def compare(_):
            with application.test_client() as client:
                response = client.post('/api/predict', data={'sample': '14'})
                self.assertEqual(response.status_code, 200)
                return response.json

        with patch('app.hog_features', wraps=app.hog_features) as features:
            with ThreadPoolExecutor(max_workers=4) as pool:
                responses = list(pool.map(compare, range(4)))
            self.assertTrue(all(result == responses[0] for result in responses))
            self.assertEqual(features.call_count, 1)


if __name__ == '__main__':
    unittest.main()
