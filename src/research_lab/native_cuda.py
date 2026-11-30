"""Compile trusted repository CUDA source with NVRTC and launch on Torch's stream.

No strings from model responses, user payloads or external files are compiled.
"""
from __future__ import annotations
import ctypes as ct
import hashlib
import os
import re
from pathlib import Path


class NativeCUDA:
    def __init__(self, torch):
        self.torch = torch
        root = Path(torch.__file__).parent
        self.dll_handle = None
        if os.name == 'nt':
            self.dll_handle = os.add_dll_directory(str(root/'lib'))
            self.compiler = ct.WinDLL(str(root/'lib/nvrtc64_120_0.dll'))
            self.driver = ct.WinDLL('nvcuda.dll')
        else:
            self.compiler = ct.CDLL('libnvrtc.so')
            self.driver = ct.CDLL('libcuda.so.1')
        signatures = {
            'nvrtcVersion':([ct.POINTER(ct.c_int),ct.POINTER(ct.c_int)],ct.c_int),
            'nvrtcCreateProgram':([ct.POINTER(ct.c_void_p),ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_void_p],ct.c_int),
            'nvrtcCompileProgram':([ct.c_void_p,ct.c_int,ct.POINTER(ct.c_char_p)],ct.c_int),
            'nvrtcGetProgramLogSize':([ct.c_void_p,ct.POINTER(ct.c_size_t)],ct.c_int),
            'nvrtcGetProgramLog':([ct.c_void_p,ct.c_void_p],ct.c_int),
            'nvrtcGetPTXSize':([ct.c_void_p,ct.POINTER(ct.c_size_t)],ct.c_int),
            'nvrtcGetPTX':([ct.c_void_p,ct.c_void_p],ct.c_int),
            'nvrtcDestroyProgram':([ct.POINTER(ct.c_void_p)],ct.c_int),
        }
        driver_sigs = {
            'cuModuleLoadData':([ct.POINTER(ct.c_void_p),ct.c_void_p],ct.c_int),
            'cuModuleGetFunction':([ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_char_p],ct.c_int),
            'cuFuncGetAttribute':([ct.POINTER(ct.c_int),ct.c_int,ct.c_void_p],ct.c_int),
            'cuLaunchKernel':([ct.c_void_p]+[ct.c_uint]*7+[ct.c_void_p,ct.POINTER(ct.c_void_p),ct.c_void_p],ct.c_int),
            'cuModuleUnload':([ct.c_void_p],ct.c_int),
        }
        for library,sigs in ((self.compiler,signatures),(self.driver,driver_sigs)):
            for name,(args,result) in sigs.items():
                function=getattr(library,name);function.argtypes=args;function.restype=result
        major,minor=ct.c_int(),ct.c_int()
        self.check(self.compiler.nvrtcVersion(ct.byref(major),ct.byref(minor)),'nvrtcVersion')
        self.version=[major.value,minor.value]
        self.modules=[]

    @staticmethod
    def check(status, operation):
        if status:
            raise RuntimeError(f'{operation} failed with NVIDIA error {status}')

    def compile(self, source, options, entry='matmul'):
        # Internal API only. Public dispatch selects a fixed registry/source file.
        program=ct.c_void_p()
        self.check(self.compiler.nvrtcCreateProgram(ct.byref(program),source.encode(),b'matmul.cu',0,None,None),'create program')
        try:
            encoded=[o.encode() for o in options]
            status=self.compiler.nvrtcCompileProgram(program,len(encoded),(ct.c_char_p*len(encoded))(*encoded))
            length=ct.c_size_t();self.compiler.nvrtcGetProgramLogSize(program,ct.byref(length))
            log=ct.create_string_buffer(max(1,length.value));self.compiler.nvrtcGetProgramLog(program,log)
            if status:
                raise RuntimeError(f'NVRTC compile {status}: {log.value.decode(errors="replace")}')
            self.check(self.compiler.nvrtcGetPTXSize(program,ct.byref(length)),'PTX size')
            ptx=ct.create_string_buffer(length.value)
            self.check(self.compiler.nvrtcGetPTX(program,ptx),'PTX')
        finally:
            self.compiler.nvrtcDestroyProgram(ct.byref(program))
        module=ct.c_void_p();self.check(self.driver.cuModuleLoadData(ct.byref(module),ptx),'load module')
        self.modules.append(module)
        function=ct.c_void_p();self.check(self.driver.cuModuleGetFunction(ct.byref(function),module,entry.encode()),'get kernel')
        attributes={}
        for index,name in enumerate(('max_threads_per_block','shared_bytes','constant_bytes','local_bytes','registers_per_thread','ptx_version','binary_version')):
            value=ct.c_int();self.check(self.driver.cuFuncGetAttribute(ct.byref(value),index,function),'kernel attribute')
            attributes[name]=value.value
        digest=hashlib.sha256(ptx.raw).hexdigest()
        artifact=Path('.research-lab/artifacts/compiled')/(digest+'.ptx')
        artifact.parent.mkdir(parents=True,exist_ok=True);artifact.write_bytes(ptx.raw)
        return function,{'nvrtc_version':self.version,'options':options,'compile_log':log.value.decode(errors='replace'),
                         'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
                         'ptx_sha256':digest,'ptx_artifact':artifact.as_posix(),
                         'ptx_has_mma_instruction':bool(re.search(r'^\s*(?:wgmma|mma)\.',ptx.value.decode(),re.MULTILINE)),
                         'attributes':attributes}

    def launch(self,function,grid,block,a,b,c,n):
        return self.bind(function,grid,block,a,b,c,n)()

    def bind(self,function,grid,block,a,b,c,n):
        """Build scalar/pointer arguments outside measured dispatch intervals."""
        arguments=[ct.c_void_p(t.data_ptr()) for t in (a,b,c)]+[ct.c_int(n)]
        return self.bind_arguments(function,grid,block,arguments,(a,b,c))

    def bind_arguments(self,function,grid,block,arguments,keepalive=()):
        """Internal trusted bindings only; retain tensors as well as scalar storage."""
        pointers=(ct.c_void_p*len(arguments))(*[ct.cast(ct.byref(arg),ct.c_void_p) for arg in arguments])
        stream=ct.c_void_p(self.torch.cuda.current_stream().cuda_stream)
        def operation():
            # Keep the objects that pointers reference alive for the binding lifetime.
            _=arguments,keepalive
            self.check(self.driver.cuLaunchKernel(function,*grid,*block,0,stream,pointers,None),'launch')
        return operation

    def close(self):
        self.torch.cuda.synchronize()
        for module in self.modules:
            self.driver.cuModuleUnload(module)
        self.modules=[]
