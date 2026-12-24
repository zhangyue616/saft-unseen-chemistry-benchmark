"""Defensive, non-executing checkpoint inspection. Standard library plus numpy only.
Never imports checkpoint-named modules; never invokes pickle globals or torch/jit loaders.
"""
from __future__ import annotations
import collections, hashlib, io, json, math, os, pickletools, re, struct, zipfile
from math import prod
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
MAX_HEADER = 16 * 1024 * 1024
MAX_PICKLE = 64 * 1024 * 1024
MAX_MEMBERS = 20000
MAX_OPS = 3000000
DTYPES = {'DoubleStorage': ('f8', 8), 'FloatStorage': ('f4', 4), 'HalfStorage': ('f2', 2), 'BFloat16Storage': ('u2', 2), 'LongStorage': ('i8', 8), 'IntStorage': ('i4', 4), 'ShortStorage': ('i2', 2), 'CharStorage': ('i1', 1), 'ByteStorage': ('u1', 1), 'BoolStorage': ('?', 1), 'UntypedStorage': ('u1', 1)}
SAFEDT = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U64': 8, 'U32': 4, 'U16': 2, 'U8': 1, 'BOOL': 1, 'F8_E4M3': 1, 'F8_E5M2': 1}

class Refusal(ValueError):
    pass

@dataclass
class Symbol:
    name: str
    args: object = None
    state: object = None
    items: object = None

@dataclass
class Storage:
    key: str
    dtype: str
    count: int
    location: str

@dataclass
class Tensor:
    storage: Storage | None
    offset: int
    shape: tuple
    stride: tuple
    requires_grad: object = None
    dtype: str | None = None

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def product(shape):
    if not isinstance(shape, (tuple, list)) or any((type(n) is not int or n < 0 for n in shape)):
        raise Refusal('invalid tensor shape')
    p = math.prod(shape)
    if p > 10 ** 12:
        raise Refusal('tensor shape exceeds inspection bound')
    return p

def _pairs_no_dups(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise Refusal('duplicate JSON key')
        d[k] = v
    return d

def parse_safetensors(path):
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        h = f.read(8)
        if len(h) != 8:
            raise Refusal('truncated safetensors length')
        n = struct.unpack('<Q', h)[0]
        if n < 2 or n > MAX_HEADER or n > size - 8:
            raise Refusal('invalid or excessive safetensors header')
        header = json.loads(f.read(n), object_pairs_hook=_pairs_no_dups)
    if not isinstance(header, dict):
        raise Refusal('safetensors header is not object')
    tensors = []
    ranges = []
    data_size = size - 8 - n
    for k, r in header.items():
        if k == '__metadata__':
            if not isinstance(r, dict) or any((not isinstance(a, str) or not isinstance(b, str) for a, b in r.items())):
                raise Refusal('invalid safetensors metadata')
            continue
        if not isinstance(r, dict) or set(r) != {'dtype', 'shape', 'data_offsets'}:
            raise Refusal('invalid safetensors tensor record')
        num = product(r['shape'])
        dt = r['dtype']
        off = r['data_offsets']
        if dt not in SAFEDT:
            raise Refusal('unsupported safetensors dtype; no safety inference')
        if not isinstance(off, list) or len(off) != 2 or any((type(x) is not int for x in off)):
            raise Refusal('invalid data offsets')
        a, b = off
        if a < 0 or b < a or b > data_size or (b - a != num * SAFEDT[dt]):
            raise Refusal('safetensors shape/byte extent mismatch')
        ranges.append((a, b))
        tensors.append({'name': k, 'dtype': dt, 'shape': r['shape'], 'numel': num, 'data_offsets': off})
    cursor = 0
    for a, b in sorted(ranges):
        if a != cursor:
            raise Refusal('safetensors overlap or hole')
        cursor = b
    if cursor != data_size:
        raise Refusal('safetensors trailing or missing data')
    return {'format': 'safetensors', 'code_bearing': False, 'static_status': 'parsed', 'tensors': tensors, 'metadata': header.get('__metadata__', {}), 'pickle_globals': []}

class StaticPickle:
    """A data-only symbolic stack machine. REDUCE and BUILD are recorded, never executed."""

    def __init__(self):
        self.globals = []
        self.persistents = []
        self.opcodes = collections.Counter()

    def run(self, data):
        if len(data) > MAX_PICKLE:
            raise Refusal('pickle exceeds static limit')
        stack = []
        memo = {}
        MARK = object()

        def popmark():
            i = len(stack) - 1
            while i >= 0 and stack[i] is not MARK:
                i -= 1
            if i < 0:
                raise Refusal('pickle mark missing')
            a = stack[i + 1:]
            del stack[i:]
            return a

        def items(obj, vals):
            if isinstance(obj, list):
                obj.extend(vals)
            elif isinstance(obj, set):
                try:
                    obj.update(vals)
                except TypeError:
                    raise Refusal('unhashable symbolic set element')
            elif isinstance(obj, Symbol):
                if obj.items is None:
                    obj.items = []
                obj.items.extend(vals)
            else:
                raise Refusal('unsupported symbolic container target')

        def sets(obj, vals):
            if len(vals) % 2:
                raise Refusal('odd dictionary item list')
            if isinstance(obj, dict):
                for k, v in zip(vals[::2], vals[1::2]):
                    try:
                        obj[k] = v
                    except TypeError:
                        raise Refusal('unhashable symbolic dictionary key')
            elif isinstance(obj, Symbol):
                if obj.items is None:
                    obj.items = {}
                for k, v in zip(vals[::2], vals[1::2]):
                    obj.items[str(k)] = v
            else:
                raise Refusal('unsupported SETITEM target')
        for ix, (op, arg, pos) in enumerate(pickletools.genops(data)):
            if ix >= MAX_OPS:
                raise Refusal('pickle op count exceeds bound')
            n = op.name
            self.opcodes[n] += 1
            if n in ['PROTO', 'FRAME']:
                continue
            if n == 'MARK':
                stack.append(MARK)
            elif n == 'STOP':
                if len(stack) != 1:
                    raise Refusal('unexpected symbolic stack at STOP')
                return stack[0]
            elif n in ['NONE', 'NEWTRUE', 'NEWFALSE']:
                stack.append({'NONE': None, 'NEWTRUE': True, 'NEWFALSE': False}[n])
            elif n in ['INT', 'BININT', 'BININT1', 'BININT2', 'LONG', 'LONG1', 'LONG4', 'FLOAT', 'BINFLOAT', 'STRING', 'BINSTRING', 'SHORT_BINSTRING', 'UNICODE', 'BINUNICODE', 'SHORT_BINUNICODE', 'BINUNICODE8', 'BINBYTES', 'SHORT_BINBYTES', 'BINBYTES8', 'BYTEARRAY8']:
                stack.append(arg)
            elif n == 'EMPTY_TUPLE':
                stack.append(())
            elif n == 'EMPTY_LIST':
                stack.append([])
            elif n == 'EMPTY_DICT':
                stack.append({})
            elif n == 'EMPTY_SET':
                stack.append(set())
            elif n in ['TUPLE', 'LIST', 'DICT', 'FROZENSET']:
                vals = popmark()
                if n == 'TUPLE':
                    stack.append(tuple(vals))
                elif n == 'LIST':
                    stack.append(vals)
                elif n == 'DICT':
                    d = {}
                    sets(d, vals)
                    stack.append(d)
                else:
                    stack.append(Symbol('frozenset', vals))
            elif n in ['TUPLE1', 'TUPLE2', 'TUPLE3']:
                c = int(n[-1])
                vals = stack[-c:]
                del stack[-c:]
                stack.append(tuple(vals))
            elif n == 'APPEND':
                v = stack.pop()
                items(stack[-1], [v])
            elif n == 'APPENDS':
                vals = popmark()
                items(stack[-1], vals)
            elif n == 'SETITEM':
                v = stack.pop()
                k = stack.pop()
                sets(stack[-1], [k, v])
            elif n == 'SETITEMS':
                vals = popmark()
                sets(stack[-1], vals)
            elif n == 'ADDITEMS':
                vals = popmark()
                items(stack[-1], vals)
            elif n in ['PUT', 'BINPUT', 'LONG_BINPUT']:
                memo[int(arg)] = stack[-1]
            elif n == 'MEMOIZE':
                memo[len(memo)] = stack[-1]
            elif n in ['GET', 'BINGET', 'LONG_BINGET']:
                stack.append(memo[int(arg)])
            elif n == 'POP':
                stack.pop()
            elif n == 'POP_MARK':
                popmark()
            elif n == 'DUP':
                stack.append(stack[-1])
            elif n == 'GLOBAL':
                name = arg.replace('\n', ' ').strip()
                self.globals.append(name)
                stack.append(Symbol(name))
            elif n == 'STACK_GLOBAL':
                name = stack.pop()
                mod = stack.pop()
                if not isinstance(name, str) or not isinstance(mod, str):
                    raise Refusal('unresolved STACK_GLOBAL')
                name = mod + ' ' + name
                self.globals.append(name)
                stack.append(Symbol(name))
            elif n in ['EXT1', 'EXT2', 'EXT4']:
                raise Refusal('extension registry opcode requires external state')
            elif n in ['PERSID', 'BINPERSID']:
                pid = arg if n == 'PERSID' else stack.pop()
                self.persistents.append(pid)
                if isinstance(pid, tuple) and len(pid) >= 5 and (pid[0] == 'storage'):
                    typ = pid[1].name.split()[-1] if isinstance(pid[1], Symbol) else str(pid[1])
                    stack.append(Storage(str(pid[2]), typ, int(pid[4]), str(pid[3])))
                else:
                    stack.append(Symbol('persistent_id', pid))
            elif n == 'REDUCE':
                args = stack.pop()
                func = stack.pop()
                name = func.name if isinstance(func, Symbol) else 'unresolved'
                if name == 'collections OrderedDict':
                    obj = {}
                elif name.startswith('torch._utils _rebuild_tensor') and isinstance(args, tuple) and (len(args) >= 4) and isinstance(args[0], Storage):
                    obj = Tensor(args[0], int(args[1]), tuple(args[2]), tuple(args[3]), args[4] if len(args) > 4 else None)
                elif name in ['torch._utils _rebuild_parameter', 'torch._utils _rebuild_parameter_with_state'] and isinstance(args, tuple) and isinstance(args[0], Tensor):
                    obj = args[0]
                else:
                    obj = Symbol(name, args)
                stack.append(obj)
            elif n in ['NEWOBJ', 'NEWOBJ_EX']:
                kwargs = stack.pop() if n == 'NEWOBJ_EX' else None
                args = stack.pop()
                cls = stack.pop()
                stack.append(Symbol(cls.name if isinstance(cls, Symbol) else 'unresolved_newobj', {'args': args, 'kwargs': kwargs}))
            elif n == 'BUILD':
                state = stack.pop()
                obj = stack[-1]
            elif n in ['INST', 'OBJ', 'NEXT_BUFFER', 'READONLY_BUFFER']:
                raise Refusal('unsupported legacy construction or out-of-band buffer')
            else:
                raise Refusal('unsupported pickle opcode ' + n)
            if n == 'BUILD':
                if isinstance(obj, Symbol):
                    obj.state = state
                elif isinstance(obj, dict):
                    pass
                else:
                    raise Refusal('unsupported symbolic BUILD target')
        raise Refusal('pickle lacks STOP')

def traverse(x, prefix='', seen=None):
    if seen is None:
        seen = set()
    if isinstance(x, (dict, list, tuple, Symbol)):
        if id(x) in seen:
            return
        seen.add(id(x))
    if isinstance(x, Tensor):
        yield (prefix, x)
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from traverse(v, prefix + '.' + str(k) if prefix else str(k), seen)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from traverse(v, prefix + '.' + str(i), seen)
    elif isinstance(x, Symbol):
        for tag, v in [('args', x.args), ('state', x.state), ('items', x.items)]:
            yield from traverse(v, prefix + '.' + tag, seen)

def scalar_metadata(x, prefix='', seen=None, depth=0):
    if depth > 10:
        return {}
    if seen is None:
        seen = set()
    if isinstance(x, (dict, list, tuple, Symbol)):
        if id(x) in seen:
            return {}
        seen.add(id(x))
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            if any((s in str(k).lower() for s in ['password', 'secret', 'access_token', 'api_key', 'authorization'])):
                continue
            p = prefix + '.' + str(k) if prefix else str(k)
            if isinstance(v, (str, int, float, bool, type(None))) and len(str(v)) < 2000:
                out[p] = v
            elif isinstance(v, (list, tuple)) and len(v) < 150 and all((isinstance(a, (str, int, float, bool, type(None))) for a in v)):
                out[p] = list(v)
            elif not isinstance(v, Tensor):
                out.update(scalar_metadata(v, p, seen, depth + 1))
    elif isinstance(x, Symbol):
        out.update(scalar_metadata(x.state, prefix + '.state', seen, depth + 1))
        out.update(scalar_metadata(x.args, prefix + '.args', seen, depth + 1))
        out.update(scalar_metadata(x.items, prefix + '.items', seen, depth + 1))
    return out

def _safe_members(z):
    infos = z.infolist()
    if len(infos) > MAX_MEMBERS:
        raise Refusal('too many archive entries')
    names = set()
    for i in infos:
        p = PurePosixPath(i.filename)
        if p.is_absolute() or '..' in p.parts or '\\' in i.filename or (':' in i.filename):
            raise Refusal('unsafe archive member path')
        if i.filename in names:
            raise Refusal('duplicate archive member')
        if i.flag_bits & 1:
            raise Refusal('encrypted archive')
        if i.file_size > 2 * 1024 ** 3:
            raise Refusal('archive member over 2GiB inspection bound')
        if i.file_size > 1024 ** 2 and i.compress_size and (i.file_size / i.compress_size > 200):
            raise Refusal('excessive archive expansion')
        names.add(i.filename)
    return infos

def embedded_serializations(obj, path='', seen=None):
    """Detect opaque nested byte containers without executing/decoding their globals."""
    if seen is None:
        seen = set()
    if isinstance(obj, (dict, list, tuple, Symbol)):
        if id(obj) in seen:
            return []
        seen.add(id(obj))
    out = []
    if isinstance(obj, (bytes, bytearray, str)):
        blob = obj
        if isinstance(blob, str):
            if not (blob.startswith('PK\x03\x04') or (len(blob) > 1 and blob[0] == '\x80' and (ord(blob[1]) <= 5))):
                return []
            try:
                blob = blob.encode('latin1')
            except UnicodeEncodeError:
                return []
        if len(blob) >= 4 and blob[:4] == b'PK\x03\x04' and zipfile.is_zipfile(io.BytesIO(blob)):
            return [{'path': path, 'kind': 'embedded_zip_bytes', 'bytes': len(blob)}]
        if len(blob) > 1 and blob[0] == 128 and (blob[1] <= 5):
            try:
                ops = list(pickletools.genops(blob))
                if ops and ops[0][0].name == 'PROTO' and (ops[-1][0].name == 'STOP'):
                    return [{'path': path, 'kind': 'embedded_pickle_bytes', 'bytes': len(blob)}]
            except Exception:
                pass
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += embedded_serializations(v, path + '.' + str(k), seen)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += embedded_serializations(v, path + '.' + str(i), seen)
    elif isinstance(obj, Symbol):
        for k, v in [('args', obj.args), ('state', obj.state), ('items', obj.items)]:
            out += embedded_serializations(v, path + '.' + k, seen)
    return out

def inspect_checkpoint(path):
    path = Path(path)
    out = {'inspector_schema_version': 2, 'sha256': sha256(path), 'size_bytes': path.stat().st_size, 'format': 'unknown', 'static_status': 'unknown', 'checkpoint_code_executed': False}
    try:
        if path.suffix == '.safetensors':
            out.update(parse_safetensors(path))
            return out
        if not zipfile.is_zipfile(path):
            out.update(format='nonzip_or_legacy', static_status='refused', reason='legacy/raw serialization is not loaded; no complete static adapter')
            return out
        with zipfile.ZipFile(path) as z:
            infos = _safe_members(z)
            names = [i.filename for i in infos]
            pkls = [n for n in names if n.endswith('.pkl')]
            code = [n for n in names if '/code/' in '/' + n or n.endswith(('.py', '.so', '.dll'))]
            out.update(format='torchscript_zip' if any((PurePosixPath(n).name == 'constants.pkl' for n in pkls)) and code else 'torch_pickle_zip' if pkls else 'zip_container', archive_members=len(names), code_bearing=bool(code or pkls), embedded_code_members=code[:100], pickle_members=pkls, pickle_globals=[], tensors=[])
            roots = []
            allglobals = []
            pstats = []
            embedded = []
            out['nested_serialized_members'] = [n for n in names if n.lower().endswith(('.pt', '.pth', '.ckpt', '.model', '.zip'))]
            for n in pkls:
                info = z.getinfo(n)
                if info.file_size > MAX_PICKLE:
                    raise Refusal('pickle member exceeds bound')
                vm = StaticPickle()
                root = vm.run(z.read(n))
                roots.append(root)
                embedded += embedded_serializations(root, n)
                allglobals += vm.globals
                out['pickle_globals'] = sorted(set(allglobals))
                pstats.append({'member': n, 'opcodes': dict(vm.opcodes), 'n_globals': len(vm.globals)})
                for key, t in traverse(root):
                    num = product(t.shape)
                    if len(t.shape) != len(t.stride) or t.offset < 0 or any((v < 0 for v in t.stride)):
                        raise Refusal('unsupported tensor stride')
                    sm = n.rsplit('/', 1)[0] + '/data/' + t.storage.key
                    dtype = t.storage.dtype
                    if dtype == 'UntypedStorage':
                        raise Refusal('untyped storage dtype requires an explicit supported adapter')
                    if sm not in names:
                        sm = 'data/' + t.storage.key
                    bounds = t.offset + sum(((a - 1) * b for a, b in zip(t.shape, t.stride))) + (1 if num else 0)
                    if dtype not in DTYPES:
                        raise Refusal('unrecognised storage dtype')
                    itemsize = DTYPES[dtype][1]
                    if sm not in names or bounds * itemsize > z.getinfo(sm).file_size:
                        raise Refusal('tensor storage extent exceeds archive member')
                    if t.storage.count * itemsize != z.getinfo(sm).file_size:
                        raise Refusal('storage declared byte count differs from archive member')
                    out['tensors'].append({'name': key, 'shape': list(t.shape), 'stride': list(t.stride), 'dtype': dtype, 'numel': num, 'storage_key': t.storage.key, 'storage_member': sm, 'offset': t.offset, 'itemsize': itemsize})
            out['pickle_globals'] = sorted(set(allglobals))
            out['pickle_statistics'] = pstats
            out['metadata'] = {}
            for root in roots:
                out['metadata'].update(scalar_metadata(root))
            out['static_status'] = 'parsed' if pkls else 'inventory_only'
            out['embedded_serialization_candidates'] = embedded
            if embedded:
                out.update(static_status='refused_nested_serialization', reason='opaque nested serialized bytes were detected and not recursively inspected')
            if any(('_load_from_bytes' in g for g in allglobals)):
                out.update(static_status='refused_nested_serialization', reason='embedded storage byte deserialization is not recursively inspected; no completeness or safe-load claim')
            if out['nested_serialized_members']:
                out.update(static_status='refused_nested_serialization', reason='nested serialized members not recursively inspected; no completeness or safe-load claim')
            out['normal_load_exposure'] = 'pickle global resolution / reconstruction' if pkls else 'embedded code' if code else 'unknown'
            out['security_verdict'] = 'not certified safe to load; inspected without execution'
            return out
    except Exception as e:
        out.update(static_status='refused', reason=type(e).__name__ + ': ' + str(e)[:400])
        return out

def read_tensor(path, record, max_bytes=64 * 1024 * 1024):
    """Materialise one primitive tensor from validated ZIP storage; never deserialize an object."""
    import numpy as np
    if record['numel'] * record['itemsize'] > max_bytes:
        raise Refusal('requested tensor exceeds materialisation limit')
    dt = np.dtype('<' + DTYPES[record['dtype']][0])
    endian = 'little'
    with zipfile.ZipFile(path) as z:
        _safe_members(z)
        bo = [n for n in z.namelist() if n.endswith('/byteorder')]
        if bo:
            endian = z.read(bo[0]).decode().strip()
        if endian not in ('little', 'big'):
            raise Refusal('invalid byteorder')
        dt = dt.newbyteorder('<' if endian == 'little' else '>')
        name = record['storage_member']
        off = record['offset'] * dt.itemsize
        shape = tuple(record['shape'])
        stride = tuple(record['stride'])
        extent = (sum(((a - 1) * b for a, b in zip(shape, stride))) + 1) * dt.itemsize if record['numel'] else 0
        if extent > max_bytes:
            raise Refusal('strided view extent exceeds limit')
        with z.open(name) as f:
            left = off
            while left:
                chunk = f.read(min(left, 1024 * 1024))
                if not chunk:
                    raise Refusal('storage short read')
                left -= len(chunk)
            data = f.read(extent)
        if len(data) != extent:
            raise Refusal('storage short read')
        return np.ndarray(shape, dtype=dt, buffer=data, strides=tuple((s * dt.itemsize for s in stride))).copy()
DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST = frozenset({'_codecs encode', 'builtins bytearray', 'builtins complex', 'builtins set', 'collections Counter', 'collections OrderedDict', 'torch BFloat16Storage', 'torch BFloat16Tensor', 'torch BoolStorage', 'torch BoolTensor', 'torch ByteStorage', 'torch ByteTensor', 'torch CharStorage', 'torch CharTensor', 'torch ComplexDoubleStorage', 'torch ComplexFloatStorage', 'torch DoubleStorage', 'torch DoubleTensor', 'torch FloatStorage', 'torch FloatTensor', 'torch HalfStorage', 'torch HalfTensor', 'torch IntStorage', 'torch IntTensor', 'torch LongStorage', 'torch LongTensor', 'torch QInt32Storage', 'torch QInt8Storage', 'torch QUInt2x4Storage', 'torch QUInt4x2Storage', 'torch QUInt8Storage', 'torch ShortStorage', 'torch ShortTensor', 'torch Size', 'torch Tensor', 'torch._tensor _rebuild_from_type_v2', 'torch._utils _rebuild_device_tensor_from_cpu_tensor', 'torch._utils _rebuild_device_tensor_from_numpy', 'torch._utils _rebuild_meta_tensor_no_storage', 'torch._utils _rebuild_nested_tensor', 'torch._utils _rebuild_parameter', 'torch._utils _rebuild_parameter_with_state', 'torch._utils _rebuild_qtensor', 'torch._utils _rebuild_sparse_tensor', 'torch._utils _rebuild_tensor', 'torch._utils _rebuild_tensor_v2', 'torch._utils _rebuild_tensor_v3', 'torch._utils _rebuild_wrapper_subclass', 'torch bfloat16', 'torch bits16', 'torch bits1x8', 'torch bits2x4', 'torch bits4x2', 'torch bits8', 'torch bool', 'torch complex128', 'torch complex32', 'torch complex64', 'torch.cuda BFloat16Storage', 'torch.cuda BFloat16Tensor', 'torch.cuda BoolStorage', 'torch.cuda BoolTensor', 'torch.cuda ByteStorage', 'torch.cuda ByteTensor', 'torch.cuda CharStorage', 'torch.cuda CharTensor', 'torch.cuda ComplexDoubleStorage', 'torch.cuda ComplexFloatStorage', 'torch.cuda DoubleStorage', 'torch.cuda DoubleTensor', 'torch.cuda FloatStorage', 'torch.cuda FloatTensor', 'torch.cuda HalfStorage', 'torch.cuda HalfTensor', 'torch.cuda IntStorage', 'torch.cuda IntTensor', 'torch.cuda LongStorage', 'torch.cuda LongTensor', 'torch.cuda ShortStorage', 'torch.cuda ShortTensor', 'torch.cuda.sparse BFloat16Tensor', 'torch.cuda.sparse ByteTensor', 'torch.cuda.sparse CharTensor', 'torch.cuda.sparse DoubleTensor', 'torch.cuda.sparse FloatTensor', 'torch.cuda.sparse HalfTensor', 'torch.cuda.sparse IntTensor', 'torch.cuda.sparse LongTensor', 'torch.cuda.sparse ShortTensor', 'torch device', 'torch float16', 'torch float32', 'torch float4_e2m1fn_x2', 'torch float64', 'torch float8_e4m3fn', 'torch float8_e4m3fnuz', 'torch float8_e5m2', 'torch float8_e5m2fnuz', 'torch float8_e8m0fnu', 'torch int1', 'torch int16', 'torch int2', 'torch int3', 'torch int32', 'torch int4', 'torch int5', 'torch int6', 'torch int64', 'torch int7', 'torch int8', 'torch.nn.parameter Parameter', 'torch per_channel_affine', 'torch per_channel_affine_float_qparams', 'torch per_channel_symmetric', 'torch per_tensor_affine', 'torch per_tensor_symmetric', 'torch qint32', 'torch qint8', 'torch quint2x4', 'torch quint4x2', 'torch quint8', 'torch.serialization _get_layout', 'torch.sparse BFloat16Tensor', 'torch.sparse ByteTensor', 'torch.sparse CharTensor', 'torch.sparse DoubleTensor', 'torch.sparse FloatTensor', 'torch.sparse HalfTensor', 'torch.sparse IntTensor', 'torch.sparse LongTensor', 'torch.sparse ShortTensor', 'torch.storage TypedStorage', 'torch.storage UntypedStorage', 'torch uint1', 'torch uint16', 'torch uint2', 'torch uint3', 'torch uint32', 'torch uint4', 'torch uint5', 'torch uint6', 'torch uint64', 'torch uint7', 'torch uint8'})

def classify_weights_only_globals(pickle_globals, allowlist=DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST) -> dict:
    """Classify symbolically extracted `GLOBAL`/`STACK_GLOBAL` symbols against PyTorch's default `weights_only=True` allowlist at zero deserializations."""
    recorded = sorted({str(g).strip() for g in pickle_globals if str(g).strip()})
    nondefault = [g for g in recorded if g not in allowlist]
    return {'within_default_allowlist': len(nondefault) == 0, 'recorded_globals': recorded, 'nondefault_globals': nondefault}
SAFEDT_NUMPY = {'F64': '<f8', 'F32': '<f4', 'F16': '<f2', 'BF16': '<u2', 'I64': '<i8', 'I32': '<i4', 'I16': '<i2', 'I8': '<i1', 'U64': '<u8', 'U32': '<u4', 'U16': '<u2', 'U8': '<u1', 'BOOL': '|?'}

def read_safetensors_tensor(path, tensor_name: str, max_bytes: int=256 * 1024 * 1024):
    """Read one tensor from a statically validated `.safetensors` archive without executing arbitrary code."""
    import numpy as np
    parsed = parse_safetensors(path)
    matches = [t for t in parsed['tensors'] if t['name'] == tensor_name]
    if len(matches) != 1:
        raise Refusal(f'safetensors key {tensor_name!r} not found')
    rec = matches[0]
    if rec['dtype'] not in SAFEDT_NUMPY:
        raise Refusal(f"unsupported safetensors numpy view dtype {rec['dtype']}")
    start, end = rec['data_offsets']
    nbytes = end - start
    if nbytes > max_bytes:
        raise Refusal('safetensors tensor exceeds materialisation bound')
    with open(path, 'rb') as f:
        hdr_len = struct.unpack('<Q', f.read(8))[0]
        f.seek(8 + hdr_len + start)
        buf = f.read(nbytes)
    if len(buf) != nbytes:
        raise Refusal('safetensors short read')
    return np.frombuffer(buf, dtype=np.dtype(SAFEDT_NUMPY[rec['dtype']])).reshape(rec['shape']).copy()

def mace_safetensors_view_specs(safetensors_path, num_species: int, skip_tp_path_shapes: dict[str, list[tuple[int, int, int]]] | None=None) -> tuple[dict[str, int | dict], tuple[str, ...]]:
    """Build static zero-execution view specifications for MACE's 16 absent-species views plus 2 global `scale_shift` scalars."""
    n = int(num_species)
    if n <= 0:
        raise ValueError('Positive num_species required.')
    parsed = parse_safetensors(safetensors_path)
    by_name = {t['name']: t['shape'] for t in parsed['tensors']}
    if 'node_embedding.linear.weight' not in by_name:
        raise Refusal('MACE node_embedding.linear.weight missing from safetensors header')
    ne_elems = prod(by_name['node_embedding.linear.weight'])
    if ne_elems == 0 or ne_elems % n != 0:
        raise Refusal('MACE node_embedding.linear.weight size not divisible by num_species')
    c_dim = ne_elems // n
    specs: dict[str, int | dict] = {'node_embedding.linear.weight': {'tensor': 'node_embedding.linear.weight', 'reshape': (n, c_dim), 'axis': 0}}
    prod_re = re.compile('products\\.\\d+\\.symmetric_contractions\\.contractions\\.\\d+\\.(?:weights_max|weights\\.\\d+)')
    for t in parsed['tensors']:
        k = t['name']
        if prod_re.fullmatch(k):
            if not t['shape'] or t['shape'][0] != n:
                raise Refusal(f"Unexpected MACE contraction species axis on {k}: {t['shape']}")
            specs[k] = 0
    skip_re = re.compile('interactions\\.(\\d+)\\.skip_tp\\.weight')
    skip_keys = sorted((k for k in by_name if skip_re.fullmatch(k)), key=lambda s: int(skip_re.fullmatch(s).group(1)))
    for k in skip_keys:
        total_elems = prod(by_name[k])
        if not skip_tp_path_shapes or k not in skip_tp_path_shapes:
            raise Refusal(f'Explicit skip_tp_path_shapes topology mapping required for MACE {k}')
        path_shapes = [tuple((int(d) for d in shp)) for shp in skip_tp_path_shapes[k]]
        if sum((prod(shp) for shp in path_shapes)) != total_elems:
            raise Refusal(f'skip_tp_path_shapes element sum mismatch on {k}')
        offset = 0
        for j, shp in enumerate(path_shapes):
            if len(shp) != 3 or shp[1] != n:
                raise Refusal(f'Unsupported MACE skip_tp path shape {shp} on {k}:path{j}')
            length = prod(shp)
            specs[f'{k}:path{j}'] = {'tensor': k, 'offset': offset, 'length': length, 'reshape': shp, 'axis': 1}
            offset += length
    e0_key = 'atomic_energies_fn.atomic_energies'
    if e0_key not in by_name:
        raise Refusal('MACE atomic_energies_fn.atomic_energies missing from safetensors header')
    if prod(by_name[e0_key]) != n:
        raise Refusal(f'MACE atomic_energies size {prod(by_name[e0_key])} != {n}')
    specs[e0_key] = {'tensor': e0_key, 'reshape': (n, 1), 'axis': 0}
    if len(specs) != 16:
        raise Refusal(f'Expected 16 MACE species views in safetensors header, found {len(specs)}')
    global_keys = ('scale_shift.scale', 'scale_shift.shift')
    for gk in global_keys:
        if gk not in by_name or prod(by_name[gk]) != 1:
            raise Refusal(f'Required MACE global scalar {gk} missing from safetensors header')
    return (specs, global_keys)

def _extract_safetensors_view(raw_cache: dict[str, object], path, key: str, spec: int | dict):
    import numpy as np
    if isinstance(spec, int):
        tensor_name = key
        offset = 0
        length = None
        reshape = None
        axis = spec
    elif isinstance(spec, dict):
        tensor_name = str(spec.get('tensor', key.split(':', 1)[0]))
        offset = int(spec.get('offset', 0))
        length = int(spec['length']) if spec.get('length') is not None else None
        reshape = tuple((int(d) for d in spec['reshape'])) if spec.get('reshape') is not None else None
        axis = int(spec['axis'])
    else:
        raise TypeError(f'Unsupported view specification for {key}: {spec!r}')
    if tensor_name not in raw_cache:
        raw_cache[tensor_name] = read_safetensors_tensor(path, tensor_name)
    arr = raw_cache[tensor_name]
    if offset != 0 or length is not None:
        flat = arr.reshape(-1)
        end = flat.size if length is None else offset + length
        if offset < 0 or end > flat.size or offset >= end:
            raise Refusal(f'Invalid slice bounds [{offset}:{end}] on {tensor_name} of size {flat.size}')
        arr = flat[offset:end]
    if reshape is not None:
        if prod(reshape) != arr.size:
            raise Refusal(f'Reshape {reshape} incompatible with size {arr.size} on {key}')
        arr = arr.reshape(reshape)
    return np.moveaxis(arr, axis, 0)

def verify_safetensors_absent_bit_identity(child_path, parent_path, absent_indices, species_tensor_axes: dict[str, int | dict], global_scalar_keys: tuple[str, ...]=(), cast_parent_fp64_to_fp32: bool=False) -> dict:
    """Verify IEEE binary32/binary64 bit-for-bit equality (including signed zero) across absent-species slices and fixed global scalars."""
    import numpy as np
    abs_idx = np.asarray(sorted(set((int(i) for i in absent_indices))), dtype=int)
    if abs_idx.size == 0:
        raise ValueError('Nonempty absent_indices required.')
    absent_checked = 0
    absent_unequal = 0
    global_checked = 0
    global_unequal = 0
    per_view = []
    child_cache: dict[str, object] = {}
    parent_cache: dict[str, object] = {}
    for key, spec in species_tensor_axes.items():
        c_arr = _extract_safetensors_view(child_cache, child_path, key, spec)[abs_idx]
        p_arr = _extract_safetensors_view(parent_cache, parent_path, key, spec)[abs_idx]
        if cast_parent_fp64_to_fp32 and p_arr.dtype == np.float64 and (c_arr.dtype == np.float32):
            p_arr = p_arr.astype(np.float32)
        if c_arr.shape != p_arr.shape or c_arr.dtype != p_arr.dtype:
            raise Refusal(f'shape/dtype mismatch on {key}')
        uint_dt = np.dtype(f'<u{c_arr.dtype.itemsize}')
        diff = int(np.count_nonzero(np.ascontiguousarray(c_arr).view(uint_dt) != np.ascontiguousarray(p_arr).view(uint_dt)))
        absent_checked += int(c_arr.size)
        absent_unequal += diff
        per_view.append({'name': key, 'kind': 'absent_species_slice', 'checked_scalars': int(c_arr.size), 'unequal_scalars': diff})
    for gkey in global_scalar_keys:
        c_g = read_safetensors_tensor(child_path, gkey)
        p_g = read_safetensors_tensor(parent_path, gkey)
        if cast_parent_fp64_to_fp32 and p_g.dtype == np.float64 and (c_g.dtype == np.float32):
            p_g = p_g.astype(np.float32)
        if c_g.size != p_g.size or c_g.dtype != p_g.dtype:
            raise Refusal(f'shape/dtype mismatch on global key {gkey}')
        uint_dt = np.dtype(f'<u{c_g.dtype.itemsize}')
        diff = int(np.count_nonzero(np.ascontiguousarray(c_g.reshape(-1)).view(uint_dt) != np.ascontiguousarray(p_g.reshape(-1)).view(uint_dt)))
        global_checked += int(c_g.size)
        global_unequal += diff
        per_view.append({'name': gkey, 'kind': 'global_invariant_scalar', 'checked_scalars': int(c_g.size), 'unequal_scalars': diff})
    return {'absent_species_checked_scalars': absent_checked, 'absent_species_unequal_scalars': absent_unequal, 'global_checked_scalars': global_checked, 'global_unequal_scalars': global_unequal, 'checked_scalar_denominator': absent_checked + global_checked, 'bitwise_unequal_numerator': absent_unequal + global_unequal, 'views': per_view}
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('--output')
    a = p.parse_args()
    d = inspect_checkpoint(a.path)
    s = json.dumps(d, indent=2, ensure_ascii=False)
    if a.output:
        Path(a.output).write_text(s, encoding='utf-8')
    else:
        print(s)
