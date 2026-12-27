"""Network-free checks of implicit selectors and redirects in both Files readers."""
import json
from types import SimpleNamespace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.serve_responses.files_client import _Pages, _file_reader, iter_file_pages, iter_file_pages_async


class FileTargets(unittest.IsolatedAsyncioTestCase):
    async def test_no_implicit_cursor_or_filter(self):
        for base, sdk, http in [('?purpose=evals', {}, {}), ('#x', {}, {}),
                                ('', {'after': 'file_a'}, {}), ('', {}, {'purpose': 'evals'})]:
            with self.subTest(base=base, sdk=sdk, http=http):
                client = Mock()
                reader = client.with_options.return_value
                reader.base_url = 'https://q4t.invalid/prefix/v1' + base
                reader.default_query = sdk
                reader._client.params = http
                with patch.dict('sys.modules', openai=SimpleNamespace(APIStatusError=RuntimeError)):
                    with self.assertRaisesRegex(ValueError, 'Unexpected SDK query'):
                        next(iter_file_pages(client))
                    with self.assertRaisesRegex(ValueError, 'Unexpected SDK query'):
                        await anext(iter_file_pages_async(client))
                reader.files.with_streaming_response.list.assert_not_called()

    def test_explicit_filter_and_cursor_with_redirects_disabled(self):
        reader = Mock()
        client = SimpleNamespace(max_retries=2, _custom_headers={}, with_options=Mock(return_value=reader))
        reader._client.headers = SimpleNamespace(raw=[])
        reader._client.follow_redirects = True
        transport = reader.request
        options = SimpleNamespace(follow_redirects=None)
        transport.side_effect = RuntimeError('redirect')

        def send(**query):
            self.assertEqual(query, dict(order='asc', after='file_1', purpose='evals', limit=2))
            return reader.request(object, options)

        reader.files.with_streaming_response.list.side_effect = send
        with patch.dict('sys.modules', openai=SimpleNamespace(APIStatusError=KeyError)):
            with self.assertRaisesRegex(RuntimeError, 'redirect'):
                next(iter_file_pages(client, limit=2, order='asc', after='file_1', purpose='evals'))
        client.with_options.assert_called_once_with(max_retries=0)
        transport.assert_called_once()
        self.assertIs(options.follow_redirects, False)
        self.assertIs(reader._client.follow_redirects, True)
        self.assertEqual(client.max_retries, 2)

    def test_shared_headers_checked_before_a_later_page_is_built(self):
        defaults = {'x-project': 'first'}
        transport = SimpleNamespace(headers=SimpleNamespace(raw=[]))
        request = Mock()
        reader = SimpleNamespace(_client=transport, _build_request=request, request=Mock(),
                                 files=SimpleNamespace(with_streaming_response='files'))
        client = SimpleNamespace(_custom_headers=defaults, with_options=Mock(return_value=reader))
        self.assertEqual(_file_reader(client), 'files')
        defaults['x-project'] = 'other'
        self.assertEqual(reader._custom_headers, {'x-project': 'first'})
        transport.headers.raw.append((b'x-owner', b'other'))
        with self.assertRaisesRegex(ValueError, 'Shared HTTP headers'):
            reader._build_request(None)
        request.assert_not_called()


class FileTimes(unittest.TestCase):
    @staticmethod
    def page(token):
        row = dict(id='file_b', object='file', purpose='user_data', created_at='TOKEN')
        return json.dumps(dict(object='list', data=[row], first_id=row['id'],
                               last_id=row['id'], has_more=True)).replace('"TOKEN"', token).encode()

    def test_exact_time_is_returned_as_an_integer(self):
        for raw, expected in (('0e-100', 0), ('20e-1', 2), ('1797508564.00', 1797508564),
                              ('9007199254740991.0', 2**53 - 1)):
            with self.subTest(raw=raw):
                pages = _Pages(2, 'asc', 'user_data', 'file_a')
                result, more = pages.accept(self.page(raw))
                stamp = result['data'][0]['created_at']
                self.assertIs(type(stamp), int)
                self.assertEqual(stamp, expected)
                self.assertTrue(more)
                self.assertEqual(pages.query['after'], 'file_b')

    def test_malformed_timestamp_cannot_advance(self):
        for raw in ('1e-400', '-1e-400', '1797508564.000000001', '9007199254740990.9',
                    '9007199254740992', '"2"', 'true', 'null', '1.5', '-1'):
            with self.subTest(raw=raw):
                pages = _Pages(2, 'asc', 'user_data', 'file_a')
                with self.assertRaises(ValueError):
                    pages.accept(self.page(raw))
                self.assertEqual(pages.query['after'], 'file_a')


class FileContinuation(unittest.IsolatedAsyncioTestCase):
    async def test_resume_after_lost_page(self):
        from contextlib import nullcontext

        class Headers(dict):
            def get_list(self, key):
                return [self[key]] if key in self else []

        class Stream:
            http_response = SimpleNamespace(status_code=200, headers=Headers({'content-type': 'application/json'}))

            def __init__(self, query):
                first = 'after' not in query
                ident = 'file_b' if first else 'file_c'
                row = dict(id=ident, object='file', purpose='evals', created_at=1 if first else 2)
                self.body = json.dumps(dict(object='list', first_id=ident, last_id=ident,
                                            data=[row], has_more=first)).encode()

            def iter_bytes(self):
                return self.chunks() if asynchronous else iter([self.body])

            async def chunks(self):
                yield self.body

        def send(**query):
            seen.append(query)
            if len(seen) == 2:
                raise ConnectionError('lost page')
            return nullcontext(Stream(query))

        for asynchronous in (False, True):
            seen = []
            options = dict(order='asc', limit=2, purpose='evals')
            def open_pages(**params):
                read = iter_file_pages_async if asynchronous else iter_file_pages
                return read(object(), **options, **params)

            async def take(iterator):
                return await anext(iterator, None) if asynchronous else next(iterator, None)

            with self.subTest(asynchronous=asynchronous), \
                    patch.dict('sys.modules', openai=SimpleNamespace(APIStatusError=RuntimeError)), \
                    patch('tools.serve_responses.files_client._file_reader', return_value=SimpleNamespace(list=send)):
                traversal = open_pages()
                first = await take(traversal)
                after = first['last_id']
                first.update(last_id='changed', has_more=False)
                with self.assertRaisesRegex(ConnectionError, 'lost page'):
                    await take(traversal)
                resumed = open_pages(after=after)
                self.assertEqual((await take(resumed))['last_id'], 'file_c')
                self.assertIsNone(await take(resumed))
                query = dict(options, after='file_b')
                self.assertEqual(seen, [options, query, query])

    def test_wrong_purpose_or_order_cannot_advance(self):
        first = dict(object='file', id='file_a', purpose='evals', created_at=2)
        for invalid in (dict(purpose='other'), dict(created_at=1)):
            second = {**first, 'id': 'file_b', **invalid}
            raw = json.dumps(dict(object='list', first_id='file_a', last_id='file_b',
                                  data=[first, second], has_more=True)).encode()
            pages = _Pages(2, 'asc', 'evals', 'file_0')
            with self.assertRaises(ValueError):
                pages.accept(raw)
            self.assertEqual(pages.query['after'], 'file_0')

    def test_reduce_only_for_a_confirmed_reservation_failure(self):
        code = 'file_list_memory_exhausted'

        class Failure(Exception):
            pass

        class Headers(dict):
            def get_list(self, key):
                return [self[key]] if key in self else []

        for reason in (code, 'unrelated'):
            error = Failure('busy')
            error.code = code
            error.status_code = 503
            error.response = SimpleNamespace(headers=Headers({'content-type': 'application/json'}),
                                             content=json.dumps(dict(error=dict(code=reason))).encode())
            reader = Mock()
            reader.list.side_effect = error
            with self.subTest(reason=reason), \
                    patch.dict('sys.modules', openai=SimpleNamespace(APIStatusError=Failure)), \
                    patch('tools.serve_responses.files_client._file_reader', return_value=reader), \
                    self.assertRaises(Failure):
                next(iter_file_pages(object(), after='file_1'))
            limits = [10000, 16, 8, 4, 2, 1] if reason == code else [10000]
            self.assertEqual([call.kwargs for call in reader.list.call_args_list],
                             [dict(after='file_1', order='desc', limit=n) for n in limits])
