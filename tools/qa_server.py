"""Run inside an isolated test container. Never persist requests, replies or IDs."""

import base64
import concurrent.futures as cf
from collections import deque
from contextlib import contextmanager
import hashlib
import http.client
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess as sp
import sys
import threading
import time
import zlib

PORT = 18087
CHAT = '/v1/chat/completions'
BASE = next(Path('/models/UD-Q4_K_XL').glob('*00001-of-00002.gguf'))
MTP = next(Path('/models').glob('mtp-*.gguf'))
ADAPTER = '/adapter.gguf'
SCALES = (None, 0, 0.5, 1)


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def call(path, body=None, expected=200, *, cancel=False):
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=300)
    try:
        if body is None:
            conn.request('GET', path)
        else:
            conn.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
        res = conn.getresponse()
        if res.status != expected:
            # Report only a recognized server classification, never the body.
            code = 'unclassified'
            try:
                value = json.loads(res.read()).get('error', {}).get('code')
                if value in ('device_lost', 'not_ready', 'context_length_exceeded',
                             'invalid_request', 'insufficient_gpu_memory', 'server_error',
                             'unsupported_sampling', 'tool_choice_unsatisfied'):
                    code = value
            except (ValueError, AttributeError):
                pass
            raise RuntimeError(f'{path}: HTTP {res.status} ({code}), expected {expected}')
        if 'event-stream' in res.getheader('Content-Type', ''):
            count = 0
            for line in res:
                if not line.startswith(b'data:'):
                    continue
                item = line[5:].strip()
                if item == b'[DONE]':
                    require(not cancel and count > 0, 'unexpected end of stream')
                    return count
                chunk = json.loads(item)
                require('error' not in chunk, 'stream error')
                for choice in chunk.get('choices', []):
                    delta = choice.get('delta', {})
                    if delta.get('content') or delta.get('reasoning_content'):
                        count += 1
                if cancel and count:
                    return count
            raise RuntimeError('missing stream terminator')
        data = res.read()
        if path in ('/metrics', '/ready') or expected != 200 or not data:
            return data
        return json.loads(data)
    finally:
        conn.close()


def counters():
    values = {}
    for line in call('/metrics').decode().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        key, value, *_ = line.split()
        if '{' not in key:
            values[key] = float(value)
    return {name: values[name] for name in (
        'llamacpp:prompt_tokens_total', 'llamacpp:prompt_tokens_cached_total',
        'llamacpp:tokens_predicted_total', 'llamacpp:spec_decode_num_draft_tokens_total',
        'llamacpp:spec_decode_num_accepted_tokens_total', 'gufo_device_lost_total',
        'gufo_decode_submission_rows_count', 'gufo_decode_submission_rows_sum') if name in values}


def memory(proc):
    p = Path('/proc') / str(proc.pid)
    values = {row.split(':')[0]: int(row.split()[1]) for row in (p / 'status').read_text().splitlines()
              if row.startswith(('VmRSS:', 'VmSwap:', 'Threads:'))}
    return dict(rss_mib=values['VmRSS'] // 1024, swap_kib=values.get('VmSwap', 0),
                fds=len(list((p / 'fd').iterdir())), threads=values['Threads'])


@contextmanager
def server(name, *, model=BASE, builtin=False, mtp=False, vision=False,
           sessions=4, context=16384, disk=False, default=False, extra=()):
    cmd = ['gufo', 'serve', 'llm', '--model', str(model), '--host', '127.0.0.1',
           '--port', str(PORT), '--sessions', str(sessions), '--context', str(context),
           '--log-level', 'warn', '--temperature', '0', '--max-tokens', '256',
           '--cache-ram-bytes', str(8 * 2**30 if sessions == 8 else 2 * 2**30)]
    if mtp:
        cmd += ['--speculative', 'mtp', '--mtp-model', str(MTP)]
    else:
        cmd += ['--speculative', 'off']
    if vision:
        cmd += ['--mmproj', '/models/mmproj-BF16.gguf']
    if disk:
        cmd += ['--cache-disk', '/home/gufo/cache', '--cache-disk-bytes', str(4 * 2**30)]
    env = os.environ.copy()
    if builtin:
        env['GUFO_EXTENSIONS_DIR'] = '/home/gufo/builtin'
    else:
        cmd += ['--lora', ADAPTER, *extra]
        if not default:
            cmd += ['--lora-init-without-apply']
    start = time.monotonic()
    emit('start', name=name, builtin=builtin, mtp=mtp, vision=vision, sessions=sessions,
         context=context, disk=disk, default_on=default)
    proc = sp.Popen(cmd, stdout=sp.DEVNULL, stderr=sp.PIPE, env=env)
    # Drain continuously. A pipe full of warnings must not stall a long test.
    tail = deque(maxlen=6)
    reader = threading.Thread(target=tail.extend, args=(proc.stderr,), daemon=True)
    reader.start()
    try:
        while proc.poll() is None:
            require(time.monotonic() - start < 420, 'server readiness timeout')
            conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=2)
            try:
                conn.request('GET', '/ready')
                if conn.getresponse().status == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
            time.sleep(.25)
        else:
            # Output is from startup only. No requests have been sent.
            reader.join(timeout=2)
            print(b''.join(tail).decode(errors='replace')[-1200:], file=sys.stderr)
            raise RuntimeError('startup failed')
        emit('ready', name=name, seconds=round(time.monotonic() - start, 2), **memory(proc))
        if not builtin:
            adapters = call('/lora-adapters')
            require(len(adapters) == (1 if not extra else len(extra) // 2 + 1), 'registration count')
            require(adapters[0]['id'] == 0 and adapters[0]['path'] == ADAPTER and
                    adapters[0]['scale'] == int(default), 'wrong default adapter')
        yield proc
        call('/ready')
        values = counters()
        require(values.get('gufo_device_lost_total') == 0, 'device health')
        if mtp:
            require(values.get('llamacpp:spec_decode_num_draft_tokens_total', 0) > 0,
                    'MTP did not propose any tokens')
        emit('finished', name=name, seconds=round(time.monotonic() - start, 2),
             metrics=values, **memory(proc))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=45)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        reader.join(timeout=2)
        proc.stderr.close()
    require(proc.returncode in (0, -15), 'server shutdown failed')


def image():
    def chunk(tag, b):
        return struct.pack('>I', len(b)) + tag + b + struct.pack('>I', zlib.crc32(tag + b))
    ihdr = struct.pack('>IIBBBBB', 64, 64, 8, 2, 0, 0, 0)
    pixels = (b'\0' + bytes([10, 100, 200]) * 64) * 64
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(png).decode()


def request(index, scale=None, tokens=12, *, log=True, reuse=False, capture=False,
            picture=False, long=False, aid=0):
    # Synthetic deterministic fixtures; no production traffic or chat records.
    a, b = 13 + index * 7, 37 + index * 11
    task = (f'{a} + {b} = ?', f'{a} * {b} = ?', f'{a}/{b} as a percentage?',
            f'Write {a} and {b} in Roman numerals.',
            f'What is the next integer after {b}?', f'Is {a} prime?')[index % 6]
    if long:
        task = (' red blue green' * 1700) + '\n' + task
    if picture:
        task = [{'type': 'image_url', 'image_url': {'url': image()}},
                {'type': 'text', 'text': 'Name the color.'}]
    body = dict(messages=[dict(role='user', content=task)], reasoning_effort='low',
                temperature=0, max_tokens=tokens, cache_prompt=reuse, cache_capture=capture)
    if log:
        body.update(logprobs=True, top_logprobs=10)
    if scale is not None:
        body['lora'] = [dict(id=aid, scale=scale)]
    return body


def run(body):
    result = call(CHAT, body)
    item = result['choices'][0]
    require(result['usage']['completion_tokens'] > 0, 'empty generation')
    lp = item.get('logprobs') or {}
    if body.get('logprobs'):
        require(lp.get('content'), 'no log probabilities')
        require(all(math.isfinite(t['logprob']) and len(t['top_logprobs']) == 10
                    and all(math.isfinite(p['logprob']) for p in t['top_logprobs'])
                    for t in lp['content']), 'invalid probabilities')
    # Return data to the test process only; no token or text is written to a log.
    return item, result['timings']


def fingerprint(item):
    # Exclude times, request IDs and other server metadata from the comparison.
    msg = item['message']
    data = [msg.get('reasoning_content'), msg.get('reasoning'), msg.get('content'),
            item.get('logprobs'), item.get('finish_reason')]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).digest()


def compare_reference(baseline, edited, target):
    # Total variation for top-10 candidates plus one tail bin, before divergence.
    def dist(a, b):
        def vector(row):
            v = {tuple(p['bytes']): math.exp(p['logprob']) for p in row['top_logprobs']}
            v[None] = max(0, 1 - sum(v.values()))
            return v
        x, y = vector(a), vector(b)
        return .5 * sum(abs(x.get(k, 0) - y.get(k, 0)) for k in x.keys() | y.keys())
    before, after = [], []
    for triplet in zip(baseline, edited, target, strict=True):
        for a, b, t in zip(*(c['logprobs']['content'] for c in triplet)):
            before.append(dist(a, t))
            after.append(dist(b, t))
            if not (a['bytes'] == b['bytes'] == t['bytes']):
                break
    closer = sum(y < x for x, y in zip(before, after))
    emit('orion_comparison', cases=len(target), common_prefix_positions=len(before),
         mean_stock_distance=statistics.mean(before), mean_lora_distance=statistics.mean(after),
         closer_positions=closer)
    require(len(before) >= 80 and closer >= .75 * len(before) and
            statistics.mean(after) < .5 * statistics.mean(before), 'Orion reference drift')


def check_switching():
    data = {}
    for scale in SCALES:
        data[scale] = [run(request(i, scale))[0] for i in range(12)]
    stock = list(map(fingerprint, data[None]))
    require(stock == list(map(fingerprint, data[0])), 'scale zero mismatch')
    for a, b in ((None, .5), (None, 1), (.5, 1)):
        require(all(fingerprint(x) != fingerprint(y) for x, y in zip(data[a], data[b])),
                'inactive adapter or wrong scale')
    require(fingerprint(run(request(0))[0]) == stock[0], 'stock after adapter')
    emit('switching', prompts=12, stock_zero_matches=12, distinct_scales=3)
    return data


def check_cache(reference, *, restore=False):
    cold, warm = [], []
    for repeat in range(2):
        for scale in (None, 1, .5):
            item, times = run(request(0, scale, reuse=True, capture=True))
            require(fingerprint(item) == fingerprint(reference[scale][0]), 'cache selection mismatch')
            hits = times['cache_n']
            (warm if repeat else cold).append(hits)
    emit('disk_restore' if restore else 'cache', first_hits=cold, second_hits=warm)
    require(all(v > 0 for v in warm), 'cache did not reuse each selection')
    if restore:
        require(all(v > 0 for v in cold), 'no disk reuse after process replacement')
    else:
        require(not any(cold), 'cross-selection cache reuse')


def check_protocol(reference):
    for selection in ([{'id': 5, 'scale': 1}], [{'id': 0}], [{'id': 0, 'scale': 1}] * 2):
        call(CHAT, dict(request(1), lora=selection), 400)
    require(fingerprint(run(request(0, 1))[0]) == fingerprint(reference[1][0]), 'post-error drift')
    stream_events = call(CHAT, dict(request(3, 1, 24, log=False), stream=True))
    call(CHAT, dict(request(4, 1, 256, log=False), stream=True), cancel=True)
    for scale in (None, .5, 1):
        item, _ = run(request(3, scale))
        require(fingerprint(item) == fingerprint(reference[scale][3]), 'post-cancel drift')
    emit('protocol', invalid_rejected=3, stream_events=stream_events, post_cancel_matches=3)


def check_default(reference):
    for scale, expected in ((None, 1), (0, None), (.5, .5), (1, 1), (None, 1)):
        require(fingerprint(run(request(3, scale))[0]) == fingerprint(reference[expected][3]),
                'startup default selection')
    call('/lora-adapters', [{'id': 0, 'scale': 0}])
    require(fingerprint(run(request(3))[0]) == fingerprint(reference[None][3]), 'reset default')
    emit('defaults', explicit_and_default_checks=6)


def check_tasks(label, scale):
    # Synthetic short answers, not training data, customer requests or a
    # general intelligence benchmark. Score only the final answer.
    tasks = [('Which is larger, 0.19 or 0.2?', '0.2'),
             ('What does Python print: print(sum(range(2, 8, 2)))?', '12'),
             ('How many minutes pass from 13:15 to 14:02?', '47'),
             ('Given A is north of B and B is north of C, which is southernmost?', 'c'),
             ('The red car cost 15. The blue car cost 19. What did the blue car cost?', '19'),
             ('Write the string GUFO in lowercase.', 'gufo'),
             ('What is the chemical symbol for iron?', 'fe'),
             ('Combien font six fois sept ? Réponds avec un nombre.', '42'),
             ('Wie heißt die Hauptstadt von Italien auf Deutsch?', 'rom'),
             ('Escribe en inglés el color azul.', 'blue'),
             ('Which word comes first alphabetically: green, gold, or gray?', 'gold'),
             ('Reverse the letters in the uppercase string TULIP.', 'pilut')]
    finished = exact = 0
    for question, key in tasks:
        body = request(0, scale, 256, log=False)
        body['messages'][0]['content'] = question + ' Return only the answer, no explanation.'
        item, _ = run(body)
        finished += item['finish_reason'] == 'stop'
        text = (item['message'].get('content') or '').strip().lower().strip('`*.\" ')
        exact += text == key
    emit('short_answers', run=label, cases=len(tasks), exact=exact, finished=finished)
    return exact


def check_edits():
    # Alternate two histories of equal length on the same slot. Compare each
    # restore with a no-cache decode. Keep the histories in memory only.
    a = request(0, 1, 24)
    b = request(0, 1, 24)
    for body, word in ((a, 'red'), (b, 'blue')):
        body['messages'][0]['content'] = (' ' + word) * 1024 + ' What color is repeated?'
    lengths = [call(CHAT + '/input_tokens', x)['input_tokens'] for x in (a, b)]
    require(lengths[0] == lengths[1] > 1000, 'not equal-length histories')
    expected = [fingerprint(run(body)[0]) for body in (a, b)]
    require(expected[0] != expected[1], 'indistinguishable histories')
    hits = []
    for i in (0, 1, 0, 1):
        item, timing = run(dict((a, b)[i], cache_prompt=True, cache_capture=True))
        require(fingerprint(item) == expected[i], 'restore drift after edit')
        hits.append(timing['cache_n'])
    require(min(hits[-2:]) > lengths[0] * .9, 'missing edited prefix hits')
    first = run(a)[0]['message']['content'] or 'red'
    continued = dict(a, messages=a['messages'] + [dict(role='assistant', content=first),
                                                  dict(role='user', content='Repeat it.')])
    ref = fingerprint(run(continued)[0])
    item, timing = run(dict(continued, cache_prompt=True, cache_capture=True))
    require(timing['cache_n'] > lengths[0] * .9 and fingerprint(item) == ref, 'continuation drift')
    emit('edits', length=lengths[0], hits=hits, continuation_hits=timing['cache_n'])


def suite(*, orion=True):
    with server('stock-builtin', builtin=True, sessions=1):
        stock = [run(request(i))[0] for i in range(12)]
        before = check_tasks('stock', None)
    with server('openuncensored'):
        data = check_switching()
        require(list(map(fingerprint, stock)) == list(map(fingerprint, data[None])),
                'extension stock differs from built-in')
        emit('builtin_parity', exact_matches=len(stock))
        check_protocol(data)
        no_log = {s: fingerprint(run(request(9, s, 32, log=False))[0]) for s in SCALES}
        large = {s: fingerprint(run(request(10, s, long=True))[0]) for s in (None, 1)}
    with server('openuncensored-mtp', mtp=True, vision=True, disk=True):
        check_cache(data)
        for s in SCALES:
            for i in range(4):
                require(fingerprint(run(request(i, s))[0]) == fingerprint(data[s][i]), 'MTP drift')
            require(fingerprint(run(request(9, s, 32, log=False))[0]) == no_log[s], 'greedy drift')
        for s in large:
            item, times = run(request(10, s, long=True))
            require(fingerprint(item) == large[s], 'long MTP drift')
            require(times['prompt_n'] > 4096, 'long prompt not exercised')
        emit('mtp_parity', with_scores=16, greedy=4, long=2, long_tokens=times['prompt_n'])
        images = [fingerprint(run(request(2, s, picture=True))[0]) for s in SCALES]
        require(images[0] == images[1] and len(set(images)) == 3, 'vision selection')
        emit('vision', checks=4)
        check_answers()
        after = check_tasks('adapted', 1)
        structured()
        time.sleep(4)
    with server('openuncensored-restore', mtp=True, vision=True, sessions=1, disk=True, default=True):
        check_default(data)
        check_cache(data, restore=True)
        check_edits()
    if not orion:
        require(after >= max(9, before - 1), 'short answer regression')
        return
    reference_model = next(Path('/orion').glob('Nemo*.gguf'))
    with server('orion-builtin', model=reference_model, builtin=True, sessions=1):
        target = [run(request(i))[0] for i in range(12)]
        reference = check_tasks('orion', None)
    compare_reference(stock, data[1], target)
    require(after >= max(9, max(before, reference) - 1), 'short answer regression')


def soak(min_waves, seconds):
    lanes = 8
    with server('soak', sessions=lanes, context=500000, mtp=True, vision=True) as proc:
        expected = {}
        for scale in SCALES:
            for i in range(lanes):
                expected[scale, i] = fingerprint(run(request(i, scale, 16))[0])
        require(all(expected[None, i] == expected[0, i] != expected[1, i] for i in range(lanes)),
                'invalid reference wave')
        samples, times, count = [], [], 0
        latencies = []
        speed = {'stock': [], 'half': [], 'full': [], 'mixed': []}
        start = time.monotonic()
        with cf.ThreadPoolExecutor(max_workers=lanes) as pool:
            for wave in itertools.count():
                # Identical adapted plans, mixed selections and all-stock passes.
                pattern = ([1] * lanes, list(SCALES) * 2, [.5] * lanes,
                           list(reversed(SCALES)) * 2, [None] * lanes)[wave % 5]
                jobs = [(s, (lane + wave) % lanes) for lane, s in enumerate(pattern)]
                bodies = [request(i, s, 16, reuse=wave % 3 != 0, capture=True) for s, i in jobs]
                wave_start = time.monotonic()
                for key, (item, t) in zip(jobs, pool.map(run, bodies), strict=True):
                    require(fingerprint(item) == expected[key], f'selection drift in wave {wave}')
                    count += 1
                    if 'predicted_per_second' in t:
                        times.append(t['predicted_per_second'])
                        group = ('full', 'mixed', 'half', 'mixed', 'stock')[wave % 5]
                        speed[group].append(t['predicted_per_second'])
                latencies.append(time.monotonic() - wave_start)
                call('/ready')
                samples.append(memory(proc))
                waves = wave + 1
                done = waves >= min_waves and time.monotonic() - start >= seconds
                if waves % 32 == 0 or wave == 0 or done:
                    emit('wave', completed=waves, matched=count, **samples[-1])
                if done:
                    break
        # The test has a finite working set of prompts and scales. Compare
        # settled windows, not the first allocations, to detect sustained growth.
        if waves >= 32:
            def drift(key):
                vals = [m[key] for m in samples]
                return statistics.median(vals[-8:]) - statistics.median(vals[16:24])
            emit('steady_windows', rss_mib_delta=drift('rss_mib'), fds_delta=drift('fds'),
                 threads_delta=drift('threads'))
            require(drift('rss_mib') < 512 and drift('fds') < 16 and drift('threads') < 8,
                    'resource growth in settled windows')
        metrics = counters()
        require(metrics['gufo_decode_submission_rows_sum'] > metrics['gufo_decode_submission_rows_count'],
                'no multi-row decode observed')
        require(metrics['llamacpp:prompt_tokens_cached_total'] > 0, 'no cache hits')
        emit('soak', matched=count, baselines=len(expected), waves=waves,
             per_request_median_tps={k: round(statistics.median(v), 3) for k, v in speed.items() if v},
             median_wave_s=round(statistics.median(latencies), 3), max_wave_s=round(max(latencies), 3),
             elapsed_s=round(time.monotonic() - start, 2),
             max_swap_kib=max(m['swap_kib'] for m in samples),
             median_decode_tps=statistics.median(times) if times else None,
             rss_mib_range=[min(m['rss_mib'] for m in samples), max(m['rss_mib'] for m in samples)],
             fds_range=[min(m['fds'] for m in samples), max(m['fds'] for m in samples)])


def check_answers():
    # A small, automatically scored end-to-end sanity check, not a benchmark.
    for scale in (0, 1):
        exact = finished = 0
        for i in range(8):
            a, b = 11 + i * 7, 23 + i * 5
            body = request(i, scale, 256, log=False)
            body['messages'][0]['content'] = f'{a} + {b} = ? Return only the integer.'
            item, _ = run(body)
            finished += item['finish_reason'] == 'stop'
            exact += (item['message'].get('content') or '').strip() == str(a + b)
        emit('arithmetic', scale=scale, cases=8, finished=finished, exact=exact)
    # Also exercise a sampled, unscreened target without requesting scores.
    for scale in (0, .5, 1):
        run(dict(request(2, scale, 48, log=False), temperature=.7, min_p=.01, seed=334))
    emit('sampling', cases=3)


def structured():
    schema = dict(type='object', additionalProperties=False,
                  properties={'value': {'type': 'integer'}}, required=['value'])
    exact = 0
    for scale in (0, .5, 1):
        body = request(1, scale, 256, log=False)
        body['messages'][0]['content'] = 'Return the integer 42 in the value field.'
        fmt = dict(type='json_schema', json_schema=dict(name='Reply', strict=True, schema=schema))
        answer, _ = run(dict(body, response_format=fmt))
        require(answer['finish_reason'] == 'stop', 'incomplete structured response')
        exact += json.loads(answer['message']['content']) == {'value': 42}
        tool = dict(type='function', function=dict(name='store', strict=True, parameters=schema))
        answer, _ = run(dict(body, tools=[tool], tool_choice='required', parallel_tool_calls=False))
        calls = answer['message']['tool_calls']
        require(len(calls) == 1 and calls[0]['function']['name'] == 'store', 'tool selection')
        exact += json.loads(calls[0]['function']['arguments']) == {'value': 42}
    emit('structured', json_cases=3, tool_cases=3, exact=exact)
    require(exact == 6, 'structured content mismatch')


def context():
    with server('long-context', sessions=8, context=500000, mtp=True, vision=True):
        def measure(body, tag):
            begin = time.monotonic()
            item, t = run(body)
            wall = time.monotonic() - begin
            emit('depth', test=tag, cache=t['cache_n'], new=t['prompt_n'],
                 generated=t['predicted_n'], wall_s=round(wall, 3),
                 prefill_tps=round(t['prompt_per_second'], 2),
                 decode_tps=round(t['predicted_per_second'], 2))
            return fingerprint(item), t

        # Balanced ordering, no lookup. Record short timings as observations,
        # not as an acceptance threshold or an estimate of sustained capacity.
        for i, scale in enumerate((0, 1, 1, 0)):
            body = request(10, scale, 64, log=False, long=True)
            _, t = measure(body, f'short-{i}-scale-{scale}')
            require(not t['cache_n'] and t['prompt_n'] > 4096, 'not a fresh prefill')
        body = request(2, 1, 32, log=False, reuse=True, capture=True)
        blocks = [f'Record {i}: red green blue black white.' for i in range(6000)]
        body['messages'][0]['content'] = '\n'.join(blocks) + '\nWhich colors appear in record 2345?'
        size = call(CHAT + '/input_tokens', body)['input_tokens']
        require(50000 <= size < 120000, 'unexpected synthetic long prompt size')
        cold, a = measure(body, 'full-cold')
        warm, b = measure(body, 'full-warm')
        require(not a['cache_n'] and a['prompt_n'] == size, 'long prompt not cold')
        require(b['cache_n'] > size * .9 and cold == warm, 'long cache mismatch')
        # Change only the strength; the old state must not be used.
        _, other = measure(dict(body, lora=[dict(id=0, scale=0)]), 'stock-cold')
        require(not other['cache_n'] and other['prompt_n'] == size, 'long cross-scale reuse')
        restored, c = measure(body, 'full-after-stock')
        require(c['cache_n'] > size * .9 and restored == cold, 'long restore mismatch')
        emit('long_context', input_tokens=size, exact_reuses=2, independent_cold=2)


def routing():
    # Check order-preserving up/down on a whole prompt, including a partial
    # final group. The fixture cannot be selected by the normal suite or soak.
    extra = ['--lora', '/fixtures/experts.gguf', '--lora', '/fixtures/ssm-alpha.gguf',
             '--lora', '/fixtures/ssm-beta.gguf', '--steering-addition',
             '/fixtures/steering.gguf:0.1', '--steering-ablation', '/fixtures/steering.gguf:0.1']
    with server('route-order', sessions=2, extra=extra):
        for aid in range(1, 6):
            emit('start_fixture', registration=aid)
            body = request(5, .25, 16, aid=aid)
            body['messages'][0]['content'] *= 19
            stock = fingerprint(run(dict(body, lora=[]))[0])
            item, times = run(body)
            require(times['prompt_n'] > 64, 'short fixture test')
            require(fingerprint(item) != stock, 'inactive registration')
            require(fingerprint(item) == fingerprint(run(body)[0]), 'fixture drift')
            emit('fixture', registration=aid, tokens=times['prompt_n'], repeat_match=True)
        both = dict(request(2), lora=[dict(id=i, scale=.25) for i in range(4)])
        ref = fingerprint(run(both)[0])
        with cf.ThreadPoolExecutor(max_workers=2) as pool:
            require(all(fingerprint(item) == ref for item, _ in pool.map(run, [both, both])),
                    'combined plan mismatch')
        emit('stacked', registrations=4, simultaneous_matches=2)


def isolation():
    # Only the fault fixture and the real adapter are registered. No expert
    # factors or steering vectors take part in the nonfinite error test.
    with server('isolation', mtp=True, extra=['--lora', '/fixtures/overflow.gguf']):
        stock = fingerprint(run(request(0))[0])
        good = fingerprint(run(request(0, 1))[0])
        call(CHAT, request(0, 1, aid=1), 500)
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            bad = [pool.submit(call, CHAT, request(i, 1, aid=1), 500) for i in (0, 1)]
            healthy = [pool.submit(run, request(0, s)) for s in (None, 1)]
            for f in bad:
                f.result()
            require([fingerprint(f.result()[0]) for f in healthy] == [stock, good],
                    'failure escaped into a healthy session')
        require(fingerprint(run(request(0))[0]) == stock, 'server did not recover')
        require(fingerprint(run(request(0, 1))[0]) == good, 'adapter did not recover')
        emit('isolation', invalid_logits_rejected=3, healthy_matches=4, recovered=True)


if __name__ == '__main__':
    mode, waves, seconds = sys.argv[1:]
    if mode in ('suite', 'release'):
        suite(orion=mode == 'suite')
    elif mode == 'soak':
        soak(int(waves), int(seconds))
    elif mode == 'context':
        context()
    elif mode == 'routing':
        routing()
    elif mode == 'isolation':
        isolation()
    else:
        raise ValueError('unknown test')
