# LLAISYS 项目深度解读

> LLAISYS (Let's Learn AI SYStem) 完整学习指南

## 📚 目录

1. [项目概览](#项目概览)
2. [核心架构](#核心架构)
3. [关键模块详解](#关键模块详解)
4. [代码组织结构](#代码组织结构)
5. [数据类型系统](#数据类型系统)
6. [Operator 系统](#operator-系统)
7. [测试框架](#测试框架)
8. [学习路线](#学习路线)
9. [关键概念深入](#关键概念深入)
10. [调试技巧](#调试技巧)
11. [Assignment 指南](#assignment-指南)

---

## 项目概览

### 什么是 LLAISYS？

**LLAISYS** (Let's Learn AI SYStem) 是一个教育性质的深度学习推理框架，旨在帮助学习者从零开始构建 AI 系统。

### 主要特点

- 🎯 **教育导向**：通过完成作业逐步构建完整系统
- 💻 **C++ 后端**：核心实现使用 C++17
- 🐍 **Python 前端**：提供 Python 接口，便于测试和使用
- 🚀 **多设备支持**：支持 CPU 和 CUDA (GPU)
- 🔧 **模块化设计**：清晰的分层架构
- 📦 **类 PyTorch**：API 设计参考 PyTorch

### 技术栈

```
编程语言：C++17, Python 3.9+, CUDA (可选)
构建工具：Xmake
依赖库：PyTorch (用于测试对比)
编译器：GCC/Clang/MSVC
```

### 项目目标

通过完成 3 个作业和多个项目，学习者将：

1. 理解深度学习框架的核心设计
2. 实现基本的张量操作
3. 实现 Transformer 相关算子
4. 完成 LLM 推理引擎
5. 掌握性能优化技巧
6. 理解多设备编程（CPU/GPU）

---

## 核心架构

### 整体分层设计

```
┌─────────────────────────────────────────────────┐
│         Python Frontend (用户接口)               │
│    - llaisys.Tensor                             │
│    - llaisys.ops.* (算子)                       │
│    - llaisys.models.* (模型)                    │
└────────────────┬────────────────────────────────┘
                 │ ctypes
┌────────────────┴────────────────────────────────┐
│         C API (导出接口)                         │
│    - include/llaisys/*.h                        │
│    - __export 函数                              │
└────────────────┬────────────────────────────────┘
                 │ 
┌────────────────┴────────────────────────────────┐
│         C++ Backend (核心实现)                   │
│  ┌──────────────────────────────────────────┐  │
│  │  Tensor Layer (张量层)                    │  │
│  │  - Tensor, TensorMeta                    │  │
│  └──────────┬───────────────────────────────┘  │
│             │                                    │
│  ┌──────────┴───────────────────────────────┐  │
│  │  Operator Layer (算子层)                  │  │
│  │  - add, linear, attention, etc.          │  │
│  └──────────┬───────────────────────────────┘  │
│             │                                    │
│  ┌──────────┴───────────────────────────────┐  │
│  │  Core Layer (核心层)                      │  │
│  │  - Context, Runtime, Storage             │  │
│  └──────────┬───────────────────────────────┘  │
└─────────────┴─────────────────────────────────┘
                 │
┌────────────────┴────────────────────────────────┐
│         Device Layer (设备层)                    │
│  - CPU: malloc/free                             │
│  - CUDA: cudaMalloc/cudaFree                    │
│  - Runtime API 抽象                             │
└─────────────────────────────────────────────────┘
```

### 控制流程

```
用户调用
    ↓
Python API (llaisys.Tensor)
    ↓
ctypes 封装 (libllaisys)
    ↓
C API (__export 函数)
    ↓
C++ 实现 (Tensor, Ops)
    ↓
Runtime API (设备抽象)
    ↓
设备执行 (CPU/CUDA)
```

---

## 关键模块详解

### 1. Context 与 Runtime 系统

**Context** 是整个框架的"控制中心"：

```cpp
// src/core/context/context.hpp
class Context {
    // 运行时对象映射
    std::unordered_map<llaisysDeviceType_t, 
                       std::vector<Runtime*>> _runtime_map;
    
    // 当前活动的运行时
    Runtime* _current_runtime;
    
    // 设置当前设备
    void setDevice(llaisysDeviceType_t device_type, int device_id);
    
    // 获取当前运行时
    Runtime& runtime();
};
```

#### 工作机制

```
Context (线程局部单例)
    │
    ├── Runtime (CPU) ───────→ cpu_runtime_api
    │
    ├── Runtime (GPU 0) ─────→ nvidia_runtime_api
    │
    └── Runtime (GPU 1) ─────→ nvidia_runtime_api
         ↑
    当前活动 Runtime
```

#### 关键特性

- **线程局部单例**：每个线程有独立的 Context
- **设备管理**：统一管理多个设备的 Runtime
- **自动切换**：通过 `setDevice()` 切换当前设备
- **延迟初始化**：首次使用时才创建 Runtime

#### 使用示例

```cpp
// 设置 CPU 设备
core::context().setDevice(LLAISYS_DEVICE_CPU, 0);

// 在 CPU 上创建张量
auto cpu_tensor = Tensor::create({100}, FLOAT32);

// 切换到 GPU
core::context().setDevice(LLAISYS_DEVICE_NVIDIA, 0);

// 在 GPU 上创建张量
auto gpu_tensor = Tensor::create({100}, FLOAT32);
```

### 2. Storage 系统

**Storage** 管理底层内存：

```cpp
// src/core/storage/storage.hpp
class Storage {
private:
    std::byte* _memory;      // 内存指针
    size_t _size;            // 内存大小（字节）
    Runtime& _runtime;       // 关联的运行时
    bool _is_host;           // 是否为主机内存
    
public:
    ~Storage() {
        _runtime.freeStorage(this);  // 自动释放
    }
    
    std::byte* memory() const;
    llaisysDeviceType_t deviceType() const;
    int deviceId() const;
};

// 类型别名
using storage_t = std::shared_ptr<Storage>;
```

#### 关键设计

- **RAII 模式**：构造时分配，析构时释放
- **设备抽象**：不关心具体分配方式
- **引用计数**：通过 `shared_ptr` 管理生命周期
- **两种内存**：
  - 设备内存（Device Memory）：在设备上分配
  - 主机内存（Host Memory）：固定的主机内存，用于快速传输

### 3. Tensor 系统

**Tensor** 是框架的核心数据结构：

```cpp
// src/tensor/tensor.hpp
struct TensorMeta {
    llaisysDataType_t dtype;           // 数据类型
    std::vector<size_t> shape;         // 形状
    std::vector<ptrdiff_t> strides;    // 步幅
};

class Tensor {
private:
    TensorMeta _meta;          // 元数据
    core::storage_t _storage;  // 存储（共享）
    size_t _offset;            // 偏移量
    
public:
    // 工厂方法
    static tensor_t create(
        const std::vector<size_t>& shape,
        llaisysDataType_t dtype,
        llaisysDeviceType_t device_type = LLAISYS_DEVICE_CPU,
        int device = 0
    );
    
    // 信息查询
    std::byte* data();
    size_t ndim() const;
    const std::vector<size_t>& shape() const;
    const std::vector<ptrdiff_t>& strides() const;
    llaisysDataType_t dtype() const;
    size_t numel() const;
    
    // 视图操作（零拷贝）
    tensor_t permute(const std::vector<size_t>& order) const;
    tensor_t slice(size_t dim, size_t start, size_t end) const;
    tensor_t view(const std::vector<size_t>& shape) const;
    
    // 数据操作
    void load(const void* src);
    tensor_t contiguous() const;
    tensor_t to(llaisysDeviceType_t device_type, int device) const;
};
```

#### 三大组成部分

1. **元数据 (Metadata)**
   - `shape`: 形状，如 `[2, 3, 4]`
   - `strides`: 步幅，如 `[12, 4, 1]`
   - `dtype`: 数据类型

2. **存储 (Storage)**
   - 指向实际内存
   - 可被多个 Tensor 共享
   - 自动管理生命周期

3. **偏移量 (Offset)**
   - 数据在 Storage 中的起始位置
   - 支持子张量（slicing）

#### Tensor 创建流程

```cpp
// 1. 用户调用
auto tensor = Tensor::create({2, 3, 4}, FLOAT32);

// 2. 计算步幅
// shape = [2, 3, 4]
// strides = [12, 4, 1]  (行优先顺序)

// 3. 创建元数据
TensorMeta meta{FLOAT32, {2,3,4}, {12,4,1}};

// 4. 分配内存
size_t total_bytes = 2 * 3 * 4 * sizeof(float) = 96 bytes
auto storage = runtime.allocateDeviceStorage(total_bytes);

// 5. 构造 Tensor
return std::make_shared<Tensor>(meta, storage, 0);
```

### 4. Runtime API 系统

**Runtime API** 提供统一的设备操作接口：

```cpp
// src/device/runtime_api.hpp
struct LlaisysRuntimeAPI {
    // 内存操作
    void* (*malloc_device)(size_t size);
    void* (*malloc_host)(size_t size);
    void (*free_device)(void* ptr);
    void (*free_host)(void* ptr);
    
    // 内存传输
    void (*memcpy_sync)(void* dst, const void* src, size_t size, 
                        llaisysMemcpyKind_t kind);
    void (*memcpy_async)(void* dst, const void* src, size_t size, 
                         llaisysMemcpyKind_t kind, void* stream);
    
    // 设备控制
    void (*device_synchronize)();
    
    // 设备信息
    llaisysDeviceType_t device_type;
};
```

#### 不同设备的实现

```cpp
// CPU 实现
namespace cpu {
    const LlaisysRuntimeAPI* getRuntimeAPI() {
        static LlaisysRuntimeAPI api = {
            .malloc_device = [](size_t size) { return malloc(size); },
            .free_device = [](void* ptr) { free(ptr); },
            .memcpy_sync = [](void* dst, const void* src, size_t size, ...) {
                memcpy(dst, src, size);
            },
            .device_type = LLAISYS_DEVICE_CPU,
            // ...
        };
        return &api;
    }
}

// CUDA 实现
namespace nvidia {
    const LlaisysRuntimeAPI* getRuntimeAPI() {
        static LlaisysRuntimeAPI api = {
            .malloc_device = [](size_t size) {
                void* ptr;
                cudaMalloc(&ptr, size);
                return ptr;
            },
            .free_device = [](void* ptr) { cudaFree(ptr); },
            .memcpy_sync = [](void* dst, const void* src, size_t size, 
                            llaisysMemcpyKind_t kind) {
                cudaMemcpyKind cuda_kind = /* 转换 */;
                cudaMemcpy(dst, src, size, cuda_kind);
            },
            .device_type = LLAISYS_DEVICE_NVIDIA,
            // ...
        };
        return &api;
    }
}
```

---

## 代码组织结构

### 目录结构

```
llaisys/
├── include/                    # C API 头文件
│   ├── llaisys.h              # 主头文件
│   └── llaisys/
│       ├── tensor.h           # Tensor C API
│       ├── ops.h              # Operators C API
│       ├── runtime.h          # Runtime C API
│       └── models/
│           └── qwen2.h        # Qwen2 模型 API
│
├── src/                        # C++ 源代码
│   ├── core/                  # 核心模块
│   │   ├── context/          # Context 实现
│   │   ├── runtime/          # Runtime 实现
│   │   ├── storage/          # Storage 实现
│   │   └── allocator/        # 内存分配器
│   │
│   ├── device/                # 设备层
│   │   ├── cpu/              # CPU 实现
│   │   │   ├── cpu_runtime_api.cpp
│   │   │   └── cpu_resource.cpp
│   │   └── nvidia/           # CUDA 实现
│   │       ├── nvidia_runtime_api.cu
│   │       └── nvidia_resource.cu
│   │
│   ├── tensor/                # Tensor 实现
│   │   ├── tensor.hpp
│   │   └── tensor.cpp
│   │
│   ├── ops/                   # 算子实现
│   │   ├── add/
│   │   │   ├── op.hpp        # 算子接口
│   │   │   ├── op.cpp        # 算子调度
│   │   │   └── cpu/          # CPU 实现
│   │   │       └── add_cpu.cpp
│   │   ├── linear/
│   │   ├── attention/
│   │   └── ...
│   │
│   ├── llaisys/               # C API 实现
│   │   ├── tensor.cc         # Tensor C API 实现
│   │   ├── ops.cc            # Ops C API 实现
│   │   └── runtime.cc        # Runtime C API 实现
│   │
│   └── utils/                 # 工具函数
│       ├── types.hpp
│       └── check.hpp
│
├── python/                     # Python 前端
│   └── llaisys/
│       ├── __init__.py
│       ├── tensor.py          # Tensor Python 包装
│       ├── ops.py             # Ops Python 包装
│       ├── runtime.py         # Runtime Python 包装
│       ├── libllaisys/        # ctypes 封装
│       │   ├── tensor.py     # Tensor ctypes
│       │   ├── ops.py        # Ops ctypes
│       │   └── llaisys_types.py
│       └── models/            # 模型实现
│           └── qwen2.py
│
├── test/                       # 测试文件
│   ├── test_tensor.py         # Tensor 测试
│   ├── test_runtime.py        # Runtime 测试
│   ├── test_infer.py          # 推理测试
│   └── ops/                   # 算子测试
│       ├── add.py
│       ├── linear.py
│       └── ...
│
├── xmake/                      # 构建配置
│   ├── cpu.lua                # CPU 编译配置
│   └── nvidia.lua             # CUDA 编译配置（需自己实现）
│
├── xmake.lua                   # 主构建文件
└── README.md
```

### 代码流转路径

#### 示例：创建张量并相加

```python
# 1. Python 用户代码
import llaisys
x = llaisys.Tensor((10,), dtype='f32')
y = llaisys.Tensor((10,), dtype='f32')
z = llaisys.ops.add(x, y)
```

**路径追踪**：

```
python/llaisys/tensor.py
    ↓ Tensor.__init__()
python/llaisys/libllaisys/tensor.py
    ↓ _lib.llaisys_tensor_create() (ctypes)
include/llaisys/tensor.h
    ↓ __export llaisys_tensor_t llaisys_tensor_create(...)
src/llaisys/tensor.cc
    ↓ 调用 C++ API
src/tensor/tensor.cpp
    ↓ Tensor::create()
src/core/runtime/runtime.cpp
    ↓ Runtime::allocateDeviceStorage()
src/device/cpu/cpu_runtime_api.cpp
    ↓ malloc_device()
```

```
python/llaisys/ops.py
    ↓ add(x, y)
python/llaisys/libllaisys/ops.py
    ↓ _lib.llaisys_ops_add() (ctypes)
include/llaisys/ops.h
    ↓ __export void llaisys_ops_add(...)
src/llaisys/ops.cc
    ↓ 调用 C++ API
src/ops/add/op.cpp
    ↓ ops::add() - 设备调度
src/ops/add/cpu/add_cpu.cpp
    ↓ cpu::add() - CPU 实现
```

---

## 数据类型系统

### 支持的数据类型

```cpp
// include/llaisys.h
typedef enum {
    LLAISYS_DTYPE_BYTE = 0,   // char (1 byte)
    LLAISYS_DTYPE_BOOL,        // bool (1 byte)
    
    // 整数类型
    LLAISYS_DTYPE_I8,          // int8_t (1 byte)
    LLAISYS_DTYPE_I16,         // int16_t (2 bytes)
    LLAISYS_DTYPE_I32,         // int32_t (4 bytes)
    LLAISYS_DTYPE_I64,         // int64_t (8 bytes)
    LLAISYS_DTYPE_U8,          // uint8_t (1 byte)
    LLAISYS_DTYPE_U16,         // uint16_t (2 bytes)
    LLAISYS_DTYPE_U32,         // uint32_t (4 bytes)
    LLAISYS_DTYPE_U64,         // uint64_t (8 bytes)
    
    // 浮点类型
    LLAISYS_DTYPE_F16,         // float16 (2 bytes) - 半精度
    LLAISYS_DTYPE_F32,         // float (4 bytes) - 单精度
    LLAISYS_DTYPE_F64,         // double (8 bytes) - 双精度
    LLAISYS_DTYPE_BF16,        // bfloat16 (2 bytes) - Brain Float
} llaisysDataType_t;
```

### 类型大小映射

| 类型 | 字节数 | 用途 |
|------|--------|------|
| F32 | 4 | 默认精度，通用 |
| F16 | 2 | 半精度，节省内存 |
| BF16 | 2 | Brain Float，训练常用 |
| F64 | 8 | 双精度，科学计算 |
| I64 | 8 | 索引，通常用于 index |
| I32 | 4 | 整数计算 |

### 类型转换工具

```cpp
// src/utils/types.hpp
namespace llaisys::utils {
    // 获取类型大小
    size_t dsize(llaisysDataType_t dtype);
    
    // 类型转换
    template<typename To, typename From>
    To cast(From value);
    
    // 示例
    bf16_t bf_val = cast<bf16_t>(3.14f);
    float f_val = cast<float>(bf_val);
}
```

### 半精度处理

对于 F16/BF16，通常需要先转换为 F32 计算：

```cpp
template <typename T>
void add_(T* c, const T* a, const T* b, size_t numel) {
    for (size_t i = 0; i < numel; i++) {
        if constexpr (std::is_same_v<T, bf16_t> || 
                      std::is_same_v<T, fp16_t>) {
            // 转为 float 计算，再转回来
            c[i] = cast<T>(
                cast<float>(a[i]) + cast<float>(b[i])
            );
        } else {
            c[i] = a[i] + b[i];
        }
    }
}
```

---

## Operator 系统

### 算子架构

每个算子采用**插件式架构**，支持多设备：

```
ops/add/
├── op.hpp          # 公共接口定义
├── op.cpp          # 设备调度逻辑
└── cpu/            # CPU 实现
    ├── add_cpu.hpp
    └── add_cpu.cpp
└── nvidia/         # CUDA 实现（可选）
    ├── add_cuda.cuh
    └── add_cuda.cu
```

### 算子实现示例

#### 1. 接口定义 (op.hpp)

```cpp
// src/ops/add/op.hpp
#pragma once
#include "../../tensor/tensor.hpp"

namespace llaisys::ops {
    void add(tensor_t c, tensor_t a, tensor_t b);
}
```

#### 2. 设备调度 (op.cpp)

```cpp
// src/ops/add/op.cpp
#include "op.hpp"
#include "cpu/add_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/add_cuda.cuh"
#endif

namespace llaisys::ops {
    void add(tensor_t c, tensor_t a, tensor_t b) {
        // 检查参数
        CHECK(c->shape() == a->shape());
        CHECK(a->shape() == b->shape());
        CHECK(c->dtype() == a->dtype());
        
        // 根据设备类型调度
        if (c->deviceType() == LLAISYS_DEVICE_CPU) {
            cpu::add(c->data(), a->data(), b->data(), 
                    c->dtype(), c->numel());
        }
#ifdef ENABLE_NVIDIA_API
        else if (c->deviceType() == LLAISYS_DEVICE_NVIDIA) {
            nvidia::add(c->data(), a->data(), b->data(), 
                       c->dtype(), c->numel());
        }
#endif
        else {
            EXCEPTION_UNSUPPORTED_DEVICE(c->deviceType());
        }
    }
}
```

#### 3. CPU 实现 (cpu/add_cpu.cpp)

```cpp
// src/ops/add/cpu/add_cpu.cpp
#include "add_cpu.hpp"

// 模板函数，支持多种类型
template <typename T>
void add_(T* c, const T* a, const T* b, size_t numel) {
    for (size_t i = 0; i < numel; i++) {
        if constexpr (std::is_same_v<T, llaisys::bf16_t> || 
                      std::is_same_v<T, llaisys::fp16_t>) {
            c[i] = llaisys::utils::cast<T>(
                llaisys::utils::cast<float>(a[i]) + 
                llaisys::utils::cast<float>(b[i])
            );
        } else {
            c[i] = a[i] + b[i];
        }
    }
}

namespace llaisys::ops::cpu {
    void add(std::byte* c, const std::byte* a, const std::byte* b,
             llaisysDataType_t type, size_t numel) {
        // 根据类型调用不同的模板实例
        switch (type) {
        case LLAISYS_DTYPE_F32:
            return add_(reinterpret_cast<float*>(c),
                       reinterpret_cast<const float*>(a),
                       reinterpret_cast<const float*>(b), numel);
        case LLAISYS_DTYPE_BF16:
            return add_(reinterpret_cast<llaisys::bf16_t*>(c),
                       reinterpret_cast<const llaisys::bf16_t*>(a),
                       reinterpret_cast<const llaisys::bf16_t*>(b), numel);
        case LLAISYS_DTYPE_F16:
            return add_(reinterpret_cast<llaisys::fp16_t*>(c),
                       reinterpret_cast<const llaisys::fp16_t*>(a),
                       reinterpret_cast<const llaisys::fp16_t*>(b), numel);
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
    }
}
```

### Assignment #2 需要实现的算子

| 算子 | 功能 | 难度 |
|------|------|------|
| argmax | 找最大值和索引 | ⭐ |
| embedding | 词嵌入查找 | ⭐ |
| linear | 线性变换 Y=XW^T+b | ⭐⭐ |
| rms_norm | RMS 归一化 | ⭐⭐ |
| rope | 旋转位置编码 | ⭐⭐⭐ |
| self_attention | 自注意力机制 | ⭐⭐⭐⭐ |
| swiglu | SwiGLU 激活函数 | ⭐⭐ |

---

## 测试框架

### 测试策略

LLAISYS 使用 **对比测试** 策略：

```python
# 核心思想：实现应该与 PyTorch 完全一致
torch_result = torch_operation(torch_tensor)
llaisys_result = llaisys_operation(llaisys_tensor)

assert check_equal(llaisys_result, torch_result)
```

### 测试工具函数

```python
# test/test_utils.py
def torch_dtype(dtype_str):
    """将字符串转换为 PyTorch dtype"""
    mapping = {
        'f32': torch.float32,
        'f16': torch.float16,
        'bf16': torch.bfloat16,
        'i64': torch.int64,
    }
    return mapping[dtype_str]

def llaisys_dtype(dtype_str):
    """将字符串转换为 LLAISYS dtype"""
    mapping = {
        'f32': llaisys.DataType.F32,
        'f16': llaisys.DataType.F16,
        'bf16': llaisys.DataType.BF16,
        'i64': llaisys.DataType.I64,
    }
    return mapping[dtype_str]

def check_equal(llaisys_tensor, torch_tensor, rtol=1e-5, atol=1e-8):
    """检查两个张量是否相等"""
    # 将 LLAISYS 张量转到 CPU
    llaisys_np = llaisys_tensor.numpy()
    torch_np = torch_tensor.cpu().numpy()
    
    return np.allclose(llaisys_np, torch_np, rtol=rtol, atol=atol)
```

### Tensor 测试示例

```python
# test/test_tensor.py
def test_tensor():
    # 创建 PyTorch 张量
    torch_tensor = torch.arange(60, dtype=torch.int64).reshape(3, 4, 5)
    
    # 创建 LLAISYS 张量
    llaisys_tensor = llaisys.Tensor(
        (3, 4, 5), 
        dtype=llaisys.DataType.I64, 
        device='cpu'
    )
    
    # 测试 load
    llaisys_tensor.load(torch_tensor.data_ptr())
    assert check_equal(llaisys_tensor, torch_tensor)
    
    # 测试 view
    torch_view = torch_tensor.view(6, 10)
    llaisys_view = llaisys_tensor.view(6, 10)
    assert llaisys_view.shape() == torch_view.shape
    assert llaisys_view.strides() == torch_view.stride()
    assert check_equal(llaisys_view, torch_view)
    
    # 测试 permute
    torch_perm = torch_tensor.permute(2, 0, 1)
    llaisys_perm = llaisys_tensor.permute(2, 0, 1)
    assert check_equal(llaisys_perm, torch_perm)
    
    # 测试 slice
    torch_slice = torch_tensor[:, :, 1:4]
    llaisys_slice = llaisys_tensor.slice(2, 1, 4)
    assert check_equal(llaisys_slice, torch_slice)
```

### 运行测试

```bash
# 测试 Tensor
python test/test_tensor.py

# 测试 Runtime
python test/test_runtime.py --device cpu

# 测试所有算子
python test/test_ops.py

# 测试模型推理
python test/test_infer.py --model /path/to/model --test
```

---

## 学习路线

### Assignment #0: 环境搭建

**目标**：熟悉项目结构，配置开发环境

**任务**：
1. 安装 Xmake, C++ 编译器, Python
2. Fork 并 Clone 项目
3. 编译并安装
   ```bash
   xmake
   xmake install
   pip install ./python/
   ```
4. 运行测试
   ```bash
   python test/test_runtime.py --device cpu
   ```
5. 下载测试模型 (DeepSeek-R1-Distill-Qwen-1.5B)

**学习重点**：
- 理解项目目录结构
- 熟悉构建流程
- 了解测试方法

### Assignment #1: Tensor (⭐⭐⭐ 重要)

**目标**：实现张量的核心操作

**需要实现的函数**：

1. **`load(const void* src)`**
   - 从主机内存加载数据到张量
   - 提示：使用 `Runtime::api()->memcpy_sync()`

2. **`isContiguous() const`**
   - 检查张量是否连续存储
   - 算法：验证 strides 是否符合行优先顺序

3. **`view(const std::vector<size_t>& shape) const`**
   - 改变张量形状（零拷贝）
   - 要求：只能对连续张量使用
   - 计算新的 strides

4. **`permute(const std::vector<size_t>& order) const`**
   - 重排维度（转置的推广）
   - 根据 order 重排 shape 和 strides

5. **`slice(size_t dim, size_t start, size_t end) const`**
   - 在指定维度上切片
   - 修改 shape[dim] 和 offset

**学习重点**：
- 深刻理解 **strides** 的含义
- 区分零拷贝操作 vs 需要拷贝的操作
- 掌握内存布局计算

**测试**：
```bash
python test/test_tensor.py
```

### Assignment #2: Operators (⭐⭐⭐⭐ 核心)

**目标**：实现 Transformer 所需的算子

**算子列表**：

| 算子 | 描述 | 输入 | 输出 |
|------|------|------|------|
| argmax | 最大值和索引 | vals: [n] | max_val: [1], max_idx: [1] |
| embedding | 词嵌入 | index: [L], weight: [V,D] | out: [L,D] |
| linear | 线性层 | in: [L,D], W: [O,D], b: [O] | out: [L,O] |
| rms_norm | RMS 归一化 | in: [L,D], weight: [D] | out: [L,D] |
| rope | 旋转位置编码 | in: [L,H,D], pos: [L] | out: [L,H,D] |
| self_attention | 自注意力 | q,k,v: [L,H,D] | out: [L,H,D] |
| swiglu | SwiGLU 激活 | gate,up: [L,I] | out: [L,I] |

**实现要求**：
- 支持 F32, F16, BF16 三种数据类型
- 参考 `src/ops/add/` 的实现方式
- 使用模板函数处理不同类型

**学习重点**：
- 理解 Transformer 各层的数学原理
- 掌握多维张量的索引计算
- 注意数值稳定性（如 softmax）

**测试**：
```bash
python test/ops/argmax.py
python test/ops/embedding.py
# ... 测试其他算子
python test/test_ops.py  # 测试所有算子
```

### Assignment #3: LLM Inference (⭐⭐⭐⭐⭐ 综合)

**目标**：实现完整的 LLM 推理引擎

**任务**：
1. 在 `src/` 中实现 Qwen2 模型的 C++ 代码
2. 在 `include/llaisys/models/qwen2.h` 定义 C API
3. 在 `src/llaisys/` 实现 C API
4. 在 `python/llaisys/libllaisys/` 实现 ctypes 封装
5. 在 `python/llaisys/models/qwen2.py` 实现 Python 接口
6. 实现 KV Cache 优化

**关键点**：
- 模型权重加载
- KV Cache 管理
- 逐 token 生成
- 与 PyTorch 输出对齐

**测试**：
```bash
python test/test_infer.py --model /path/to/model --test
```

**学习重点**：
- 理解 Transformer 推理流程
- 掌握 KV Cache 原理
- 端到端系统集成

---

## 关键概念深入

### 1. Strides（步幅）

**Strides 是理解 Tensor 的核心概念**。

#### 定义

Strides 表示在每个维度上移动一个位置时，在内存中跳过的**元素数量**。

#### 计算方法（行优先）

对于形状 `[d0, d1, d2, ..., dn]` 的张量：

```cpp
strides[n] = 1
strides[n-1] = shape[n]
strides[n-2] = shape[n-1] * strides[n-1]
...
strides[0] = shape[1] * strides[1]
```

#### 示例

```
shape = [2, 3, 4]

计算 strides：
strides[2] = 1
strides[1] = shape[2] = 4
strides[0] = shape[1] * strides[1] = 3 * 4 = 12

结果：strides = [12, 4, 1]
```

#### 内存布局

```
内存中的实际布局：
[0, 1, 2, 3,  4, 5, 6, 7,  8, 9, 10, 11,  12, 13, 14, 15,  16, 17, 18, 19,  20, 21, 22, 23]
 └─────────┘  └─────────┘  └──────────┘   └──────────┘   └──────────┘   └──────────┘
  [0][0]       [0][1]       [0][2]         [1][0]         [1][1]         [1][2]

tensor[0][0][0] = memory[0 * 12 + 0 * 4 + 0 * 1] = memory[0]
tensor[0][1][2] = memory[0 * 12 + 1 * 4 + 2 * 1] = memory[6]
tensor[1][2][3] = memory[1 * 12 + 2 * 4 + 3 * 1] = memory[23]
```

#### 索引公式

访问元素 `tensor[i0][i1][i2]....[in]` 的内存位置：

```cpp
offset = i0 * strides[0] + i1 * strides[1] + ... + in * strides[n]
address = base_address + offset * element_size
```

#### Transpose 示例

```cpp
// 原始张量
shape = [2, 3, 4]
strides = [12, 4, 1]

// 转置后 (permute(2, 0, 1))
new_shape = [4, 2, 3]
new_strides = [1, 12, 4]  // 重排 strides

// 访问 transposed[k][i][j] 等价于 original[i][j][k]
// transposed[1][0][2] = memory[1 * 1 + 0 * 12 + 2 * 4] = memory[9]
// original[0][2][1] = memory[0 * 12 + 2 * 4 + 1 * 1] = memory[9]
// 相同！
```

### 2. 连续性（Contiguity）

#### 定义

张量是**连续的**，当且仅当元素在内存中是紧密排列的，按行优先顺序存储。

#### 判断方法

```cpp
bool Tensor::isContiguous() const {
    size_t expected_stride = 1;
    // 从最后一维向前检查
    for (size_t i = ndim(); i > 0; i--) {
        size_t dim = i - 1;
        if (_meta.strides[dim] != expected_stride) {
            return false;  // 不连续
        }
        expected_stride *= _meta.shape[dim];
    }
    return true;  // 连续
}
```

#### 示例

```cpp
// 连续
shape = [2, 3, 4], strides = [12, 4, 1] ✓

// 不连续（转置后）
shape = [4, 2, 3], strides = [1, 12, 4] ✗

// 不连续（切片后）
shape = [2, 2, 4], strides = [12, 4, 1] ✗
// 因为跳过了某些元素
```

### 3. 零拷贝操作

**核心原则**：凡是只改变 `index → address` 映射规则的操作，都应该是 O(1) 零拷贝。

| 操作 | 改变什么 | 是否拷贝 |
|------|---------|---------|
| permute | strides 顺序 | ✗ 零拷贝 |
| transpose | shape 和 strides | ✗ 零拷贝 |
| slice | shape 和 offset | ✗ 零拷贝 |
| view | shape 和 strides | ✗ 零拷贝（连续时） |
| reshape | shape 和 strides | ✗ 零拷贝（可能） |
| contiguous | 无（如已连续） | ✓ 可能拷贝 |
| to(device) | 设备 | ✓ 拷贝 |

---

## 调试技巧

### 1. 使用 debug() 函数

```cpp
// C++
tensor->debug();

// 输出：
// Tensor: shape[ 2 3 4 ] strides[ 12 4 1 ] dtype=FLOAT32
// 0.1 0.2 0.3 0.4
// 0.5 0.6 0.7 0.8
// ...
```

```python
# Python
tensor.debug()
```

### 2. 对比 PyTorch

```python
# 在每个操作后对比
import torch
import llaisys

torch_t = torch.randn(2, 3, 4)
llaisys_t = llaisys.Tensor((2, 3, 4), dtype='f32')
llaisys_t.load(torch_t.data_ptr())

# 对比形状和步幅
print(f"Shape - Torch: {torch_t.shape}, LLAISYS: {llaisys_t.shape()}")
print(f"Strides - Torch: {torch_t.stride()}, LLAISYS: {llaisys_t.strides()}")

# 对比数据
assert check_equal(llaisys_t, torch_t)
```

### 3. 检查内存地址

```cpp
std::cout << "Data pointer: " << (void*)tensor->data() << std::endl;

// 验证零拷贝
auto t2 = t1->transpose();
assert(t1->data() == t2->data());  // 应该相同
```

### 4. 逐元素检查

```python
# 对于小张量，逐元素对比
torch_np = torch_tensor.numpy()
llaisys_np = llaisys_tensor.numpy()

for i in range(len(torch_np.flat)):
    if abs(torch_np.flat[i] - llaisys_np.flat[i]) > 1e-5:
        print(f"Mismatch at index {i}: {torch_np.flat[i]} vs {llaisys_np.flat[i]}")
```

### 5. 使用 GDB/LLDB

```bash
# 编译为 debug 模式
xmake f -m debug
xmake

# 使用 GDB
gdb python
(gdb) run test/test_tensor.py
(gdb) break Tensor::create
(gdb) print _meta.shape
```

### 6. 添加断言

```cpp
// 在关键位置添加检查
#include "check.hpp"

void some_function(tensor_t t) {
    CHECK(t->ndim() == 3);
    CHECK(t->shape()[0] > 0);
    CHECK(t->isContiguous());
}
```

---

## Assignment 指南

### Assignment #1 实现提示

#### Task 1.1: load()

```cpp
void Tensor::load(const void* src_) {
    // 1. 设置设备上下文
    core::context().setDevice(this->deviceType(), this->deviceId());
    
    // 2. 确定拷贝方向
    llaisysMemcpyKind_t kind;
    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        kind = LLAISYS_MEMCPY_H2H;  // Host to Host
    } else {
        kind = LLAISYS_MEMCPY_H2D;  // Host to Device
    }
    
    // 3. 执行拷贝
    size_t bytes = this->numel() * this->elementSize();
    core::context().runtime().api()->memcpy_sync(
        this->data(),      // 目标
        src_,              // 源
        bytes,             // 字节数
        kind               // 拷贝类型
    );
}
```

#### Task 1.2: isContiguous()

```cpp
bool Tensor::isContiguous() const {
    size_t expected_stride = 1;
    for (size_t i = ndim(); i > 0; i--) {
        size_t dim = i - 1;
        if (_meta.strides[dim] != expected_stride) {
            return false;
        }
        expected_stride *= _meta.shape[dim];
    }
    return true;
}
```

#### Task 1.3: view()

```cpp
tensor_t Tensor::view(const std::vector<size_t>& new_shape) const {
    // 1. 检查是否连续
    CHECK(this->isContiguous());
    
    // 2. 检查元素数量
    size_t new_numel = std::accumulate(new_shape.begin(), new_shape.end(), 
                                       1UL, std::multiplies<size_t>());
    CHECK(new_numel == this->numel());
    
    // 3. 计算新的 strides
    std::vector<ptrdiff_t> new_strides(new_shape.size());
    size_t stride = 1;
    for (size_t i = new_shape.size(); i > 0; i--) {
        new_strides[i-1] = stride;
        stride *= new_shape[i-1];
    }
    
    // 4. 创建新的 meta
    TensorMeta new_meta{_meta.dtype, new_shape, new_strides};
    
    // 5. 返回新张量（共享 storage）
    return std::make_shared<Tensor>(new_meta, _storage, _offset);
}
```

#### Task 1.4: permute()

```cpp
tensor_t Tensor::permute(const std::vector<size_t>& order) const {
    // 1. 检查 order 的有效性
    CHECK(order.size() == ndim());
    
    // 2. 重排 shape 和 strides
    std::vector<size_t> new_shape(ndim());
    std::vector<ptrdiff_t> new_strides(ndim());
    
    for (size_t i = 0; i < ndim(); i++) {
        new_shape[i] = _meta.shape[order[i]];
        new_strides[i] = _meta.strides[order[i]];
    }
    
    // 3. 创建新张量
    TensorMeta new_meta{_meta.dtype, new_shape, new_strides};
    return std::make_shared<Tensor>(new_meta, _storage, _offset);
}
```

#### Task 1.5: slice()

```cpp
tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    // 1. 检查参数
    CHECK(dim < ndim());
    CHECK(start < end);
    CHECK(end <= _meta.shape[dim]);
    
    // 2. 复制 meta
    TensorMeta new_meta = _meta;
    
    // 3. 修改 shape
    new_meta.shape[dim] = end - start;
    
    // 4. 计算新的 offset
    size_t new_offset = _offset + start * _meta.strides[dim] * elementSize();
    
    // 5. 创建新张量
    return std::make_shared<Tensor>(new_meta, _storage, new_offset);
}
```

---

## 总结

### 核心设计原则

1. **分层架构**：清晰的职责分离
2. **设备抽象**：统一的 Runtime API
3. **零拷贝优化**：Storage/Tensor 分离
4. **类型安全**：模板 + 枚举
5. **测试驱动**：对比 PyTorch 验证

### 学习建议

1. **先理解，后实现**：深入理解 strides 和内存布局
2. **参考现有代码**：学习 add 算子的实现方式
3. **频繁测试**：每完成一个函数就测试
4. **对比调试**：与 PyTorch 逐步对比
5. **循序渐进**：按 Assignment 顺序完成

### 关键文件速查

| 功能 | 头文件 | 实现文件 |
|------|--------|---------|
| Tensor | `src/tensor/tensor.hpp` | `src/tensor/tensor.cpp` |
| Storage | `src/core/storage/storage.hpp` | `src/core/storage/storage.cpp` |
| Context | `src/core/context/context.hpp` | `src/core/context/context.cpp` |
| Runtime | `src/core/runtime/runtime.hpp` | `src/core/runtime/runtime.cpp` |
| Operators | `src/ops/*/op.hpp` | `src/ops/*/op.cpp` |

### 推荐阅读顺序

1. ✅ 本文档（项目概览）
2. ✅ `Storage-Tensor-Design-Analysis.md`（设计深度解析）
3. ✅ `README.md`（项目说明）
4. ✅ `src/tensor/tensor.hpp`（Tensor 接口）
5. ✅ `src/ops/add/`（算子示例）
6. ✅ `test/test_tensor.py`（测试示例）

---

**文档版本**：v1.0  
**最后更新**：2026-01-18  
**作者**：LLAISYS Learning Guide  
**相关文档**：`Storage-Tensor-Design-Analysis.md`
