"""Typed C ABI for the optional parallel expectation-semiring kernel."""
import ctypes
from pathlib import Path
import numpy as np
from mode_choice.defaults import SAMPLING_WORKSPACE_BYTES


class NativeMoments:
    def __init__(self, library, threads):
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.threads = int(threads)
        if self.threads <= 0:
            raise ValueError('Expected calibration threads must be positive')
        double = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        integer = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
        self.function = self.library.tour_moments
        self.function.argtypes = [ctypes.c_int64]*3 + [double,ctypes.c_void_p,double,ctypes.c_void_p]
        self.function.argtypes += [integer,integer,integer,integer,integer,double,integer,ctypes.c_int64,ctypes.c_int]
        self.function.restype = ctypes.c_int
        self.packed = {}
        self.bytes = 0

    def evaluate(self, values, layers, plan, rewards=None):
        if values.ndim!=3 or values.shape[1]!=plan.num_trips or len(layers)!=plan.num_trips:
            raise ValueError('Native utility dimensions disagree with the tour graph')
        # Packed topology is bounded independently of live numerical workspaces.
        if plan not in self.packed:
            arrays = [np.r_[0,np.cumsum([len(layer['source']) for layer in layers])],
                      np.r_[0,np.cumsum([1,*[layer['states'] for layer in layers]])]]
            arrays += [np.concatenate([layer[key] for layer in layers]) for key in ('source','target','mode')]
            arrays = [np.ascontiguousarray(array,dtype=np.int64) for array in arrays]
            history = np.concatenate([np.zeros(len(layer['source'])) if layer['history'] is None else layer['history'] for layer in layers])
            packed = (*arrays,np.ascontiguousarray(history,dtype=float),
                       np.asarray(plan.final_targets or (plan.final_target,),dtype=np.int64))
            size = sum(array.nbytes for array in packed)
            while self.packed and self.bytes+size>SAMPLING_WORKSPACE_BYTES:
                old = self.packed.pop(next(iter(self.packed)))
                self.bytes -= sum(array.nbytes for array in old)
            if size<=SAMPLING_WORKSPACE_BYTES:
                self.packed[plan] = packed
                self.bytes += size
        else:
            packed = self.packed[plan]
        values = np.ascontiguousarray(values,dtype=float)
        rewards = None if rewards is None else np.ascontiguousarray(rewards,dtype=float)
        if rewards is not None and rewards.shape!=values.shape:
            raise ValueError('Native rewards disagree with utility dimensions')
        probabilities = np.empty_like(values)
        derivative = None if rewards is None else np.empty_like(values)
        status = self.function(*values.shape,values,None if rewards is None else rewards.ctypes.data,
                               probabilities,None if derivative is None else derivative.ctypes.data,
                               *packed,len(packed[-1]),self.threads)
        if status:
            raise ValueError({1:'Invalid native tour graph',2:'Tour has no feasible sequence returning its vehicles',
                              3:'Native expectation kernel could not allocate its workspace'}.get(status,'Native expectation failure'))
        return probabilities,derivative
