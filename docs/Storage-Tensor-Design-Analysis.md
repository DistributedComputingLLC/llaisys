# Storage 与 Tensor 分离设计深度解析

> 本文档深入分析 LLAISYS 框架中 Storage 和 Tensor 分离设计的核心动机和实现细节

## 📚 目录

1. [设计概述](#设计概述)
2. [设计动机 #1：零拷贝视图操作](#设计动机-1零拷贝视图操作)
3. [设计动机 #2：内存管理和资源共享](#设计动机-2内存管理和资源共享)
4. [设计动机 #3：设备内存管理的复杂性](#设计动机-3设备内存管理的复杂性)
5. [设计动机 #4：支持高级操作](#设计动机-4支持高级操作)
6. [设计动机 #5：内存池和性能优化](#设计动机-5内存池和性能优化)
7. [设计动机 #6：与业界标准一致](#设计动机-6与业界标准一致)
8. [设计对比总结](#设计对比总结)
9. [实际代码示例](#实际代码示例)
10. [核心哲学](#核心哲学)

---

## 设计概述

在 LLAISYS 框架中，采用了 **Storage 与 Tensor 分离** 的设计模式：

```cpp
// Storage: 管理原始内存
class Storage {
    std::byte* _memory;      // 实际内存指针
    size_t _size;            // 内存大小
    Runtime& _runtime;       // 关联的运行时
    bool _is_host;           // 是否为主机内存
};

// Tensor: 管理元数据（"视图"）
class Tensor {
    TensorMeta _meta;                // 元数据（shape, strides, dtype）
    std::shared_ptr<Storage> _storage;  // 指向 Storage 的智能指针
    size_t _offset;                  // 数据在 Storage 中的偏移
};
```

### 核心思想

- **Storage**：只负责内存的生命周期管理（分配和释放）
- **Tensor**：只负责数据的逻辑结构描述（形状、步幅、类型）
- **多个 Tensor 可以共享同一个 Storage**，但拥有不同的元数据

---

## 设计动机 #1：零拷贝视图操作

### 问题场景

假设有一个大型张量（1GB），需要进行以下操作：

```python
# PyTorch 示例
x = torch.randn(1000, 1000, 1000)  # 1GB 数据

# 常见操作
x_t = x.transpose(0, 1)      # 转置
x_slice = x[:, :500, :]      # 切片
x_view = x.view(-1, 1000)    # 重塑形状
```

### 方案对比

#### ❌ 糟糕的设计（Tensor 直接管理内存）

```cpp
Tensor transpose(Tensor t) {
    Tensor result = allocate_new_memory(t.size);
    // 拷贝并重排数据 - 需要拷贝 1GB！
    for (int i = 0; i < t.rows; i++) {
        for (int j = 0; j < t.cols; j++) {
            result[j][i] = t[i][j];
        }
    }
    return result;
}
```

**代价**：
- 时间复杂度：O(n)
- 空间复杂度：O(n)
- 数据传输：1GB

#### ✅ 优秀的设计（Storage/Tensor 分离）

```cpp
tensor_t Tensor::transpose() {
    TensorMeta new_meta = _meta;
    // 只交换 shape 和 strides
    std::swap(new_meta.shape[0], new_meta.shape[1]);
    std::swap(new_meta.strides[0], new_meta.strides[1]);
    
    // 共享同一个 Storage，零拷贝！
    return std::make_shared<Tensor>(new_meta, _storage, _offset);
}
```

**代价**：
- 时间复杂度：O(1)
- 空间复杂度：O(1)
- 数据传输：0 字节

### 性能提升

对于常见的张量操作，性能对比：

| 操作 | 传统方式 | Storage/Tensor 分离 | 性能提升 |
|------|---------|-------------------|---------|
| transpose | O(n) | O(1) | 数百倍到数千倍 |
| slice | O(n) | O(1) | 数百倍到数千倍 |
| view/reshape | O(n) | O(1) | 数百倍到数千倍 |
| permute | O(n) | O(1) | 数百倍到数千倍 |

凡是只改变 index → address 映射规则的操作，
都应该是 O(1) zero-copy。

---

## 设计动机 #2：内存管理和资源共享

### 智能指针管理生命周期

```cpp
// src/core/core.hpp
using storage_t = std::shared_ptr<Storage>;

// src/tensor/tensor.hpp
class Tensor {
    core::storage_t _storage;  // shared_ptr，自动引用计数
};
```

### 自动引用计数示例

```cpp
{
    // 创建原始张量，Storage 引用计数 = 1
    auto t1 = Tensor::create({1000, 1000}, FLOAT32);
    
    // 创建转置视图，共享 Storage，引用计数 = 2
    auto t2 = t1->transpose();
    
    // 创建切片视图，引用计数 = 3
    auto t3 = t1->slice(0, 0, 500);
    
    // t1 超出作用域，引用计数 = 2
}
// t2, t3 超出作用域，引用计数 = 0
// Storage 自动释放内存
```

### 避免悬空指针

```cpp
tensor_t create_slice(tensor_t input) {
    return input->slice(0, 0, 100);
}

// 使用
{
    auto original = Tensor::create({1000}, FLOAT32);
    auto slice = create_slice(original);
    
    // original 被销毁了，但 slice 仍然安全
    // 因为 Storage 的引用计数 > 0
    slice->debug();  // 仍然可以正常访问
}
```

### 关键优势

1. **自动内存管理**：不需要手动 free/delete
2. **安全性**：避免悬空指针和内存泄漏
3. **灵活性**：多个 Tensor 可以安全地共享数据
4. **RAII 模式**：资源获取即初始化，自动清理

---

## 设计动机 #3：设备内存管理的复杂性

### 多设备内存类型

在现代 AI 系统中，存在多种内存类型：

```
CPU 内存
├── 普通内存（malloc）
└── 固定内存（cudaMallocHost/pinned memory）

GPU 内存
├── 设备内存（cudaMalloc）
├── 统一内存（cudaMallocManaged）
└── 纹理内存（texture memory）
```

### Storage 负责设备抽象

```cpp
// src/core/storage/storage.cpp
Storage::~Storage() {
    _runtime.freeStorage(this);  // 委托给 Runtime
}

// Runtime 知道如何正确释放不同类型的内存
void Runtime::freeStorage(Storage* storage) {
    if (storage->isHost()) {
        cudaFreeHost(storage->memory());     // 固定内存
    } else if (deviceType() == CPU) {
        free(storage->memory());             // 普通 malloc
    } else if (deviceType() == CUDA) {
        cudaFree(storage->memory());         // GPU 内存
    }
}
```

### 如果 Tensor 直接管理内存

每个 Tensor 都需要知道：

- ❌ 内存在哪个设备上？
- ❌ 用什么方式分配的？
- ❌ 用什么方式释放？
- ❌ 跨设备拷贝怎么处理？
- ❌ 如何同步？

这会导致：
- 代码重复
- 职责不清
- 难以维护
- 容易出错

### 分离后的清晰职责

- **Storage**：专注内存管理
  - 知道分配方式
  - 知道所在设备
  - 知道如何释放
  
- **Tensor**：专注逻辑操作
  - 不关心内存细节
  - 只关心数据结构
  - 通过 Storage 接口访问内存

---

## 设计动机 #4：支持高级操作

### 1. In-place 操作

多个 Tensor 共享 Storage，允许修改影响所有视图：

```python
# PyTorch 示例
x = torch.randn(10, 10)
y = x.view(100)      # y 和 x 共享内存
y.fill_(0)           # 修改 y
print(x)             # x 也变成 0 了！
```

实现机制：

```cpp
void Tensor::fill_(float value) {
    // 直接修改共享的 Storage
    float* data = reinterpret_cast<float*>(
        _storage->memory() + _offset
    );
    for (size_t i = 0; i < numel(); i++) {
        data[i] = value;
    }
}
```

### 2. 子张量和切片

```cpp
// 原始张量：[2, 3, 4] shape, 24 个元素
auto full = Tensor::create({2, 3, 4}, FLOAT32);

// 切片：[2, 2, 4] shape
auto sliced = full->slice(1, 0, 2);  // 取第 1 维的前 2 个

// 关键：sliced 和 full 共享同一个 Storage
// 但 sliced 的视图只能看到部分数据
```

#### 内存布局示意

```
Storage 内存：[0 1 2 3 | 4 5 6 7 | 8 9 10 11 | 12 13 14 15 | 16 17 18 19 | 20 21 22 23]
               ↑                                                                      ↑
full tensor:   起点 (offset=0, shape=[2,3,4])                                         终点

sliced:        起点 (offset=0, shape=[2,2,4])，只访问部分元素
               通过 strides 控制访问模式
```

### 3. 复杂的维度操作

```cpp
// permute: 重排维度
auto t1 = create({2, 3, 4});  // shape=[2,3,4], strides=[12,4,1]
auto t2 = t1->permute({2,0,1}); // shape=[4,2,3], strides=[1,12,4]

// 两者共享 Storage，但访问顺序完全不同
// t1[i][j][k] 和 t2[k][i][j] 访问同一个元素
```

---

## 设计动机 #5：内存池和性能优化

### 深度学习中的内存使用模式

```python
# 前向传播产生大量临时张量
for layer in model:
    x = layer.forward(x)  # 每层产生新的中间结果
    # 之前的中间结果很快就不需要了
```

### 没有 Storage 分离的问题

```cpp
// 每个中间结果都需要 malloc/free
auto x = create_tensor(...);  // malloc - 慢！
auto h = layer1(x);           // malloc - 慢！
auto y = layer2(h);           // malloc - 慢！
// h 不再需要               // free - 慢！
```

**问题**：
- malloc/free 是系统调用，非常慢（尤其是 GPU 的 cudaMalloc）
- 频繁分配导致内存碎片
- 无法有效复用内存

### 有了 Storage 分离的优化

```cpp
// Runtime 可以实现内存池
class Runtime {
    std::vector<Storage*> _storage_pool;  // 缓存已释放的 Storage
    
    storage_t allocateDeviceStorage(size_t size) {
        // 尝试从池中复用
        if (auto reused = find_in_pool(size)) {
            return reused;
        }
        // 否则分配新的
        return new_storage(size);
    }
    
    void freeStorage(Storage* storage) {
        // 不立即释放，放入池中
        _storage_pool.push_back(storage);
    }
};
```

### 性能提升

| 场景 | 无内存池 | 有内存池 | 提升 |
|------|---------|---------|------|
| LLM 前向传播 | ~100ms | ~20ms | 5x |
| 训练迭代 | ~500ms | ~100ms | 5x |

---

## 设计动机 #6：与业界标准一致

### 主流框架对比

所有现代深度学习框架都采用这种设计：

| 框架 | Storage 概念 | Tensor 概念 | 共享内存 |
|------|-------------|------------|---------|
| **PyTorch** | `torch.Storage` | `torch.Tensor` | ✅ |
| **NumPy** | `ndarray.data` (buffer) | `ndarray` | ✅ |
| **TensorFlow** | `Buffer` | `Tensor` | ✅ |
| **JAX** | `DeviceArray.device_buffer` | `DeviceArray` | ✅ |
| **LLAISYS** | `Storage` | `Tensor` | ✅ |

### PyTorch 实际例子

```python
import torch

x = torch.randn(2, 3)
y = x.transpose(0, 1)

# 验证共享内存
print(x.data_ptr() == y.data_ptr())  # True！
print(x.storage().data_ptr() == y.storage().data_ptr())  # True

# 修改 y 影响 x
y[0, 0] = 999
print(x[0, 0])  # 999

# 查看 Storage
print(x.storage())  # Storage 包含所有 6 个元素
print(y.storage())  # 同一个 Storage
```

### NumPy 实际例子

```python
import numpy as np

x = np.arange(12).reshape(3, 4)
y = x.T  # 转置

# 验证共享内存
print(x.data == y.data)  # True，共享 buffer

# 修改 y 影响 x
y[0, 0] = 999
print(x[0, 0])  # 999
```

### 为什么业界都这么做？

因为这是**经过实践检验的最佳实践**：

1. ✅ 性能最优（零拷贝）
2. ✅ 内存效率最高
3. ✅ 实现灵活
4. ✅ 易于维护
5. ✅ 用户体验一致

---

## 设计对比总结

### 方案 A：Tensor 直接管理内存（❌ 不推荐）

```cpp
class Tensor {
    std::byte* _data;           // 直接拥有内存
    std::vector<size_t> _shape;
    std::vector<ptrdiff_t> _strides;
    
    ~Tensor() { 
        free(_data);  // 直接释放
    }
};
```

#### 缺点

| 问题 | 影响 |
|------|------|
| ❌ 每次操作都需要拷贝 | 性能差 100-1000 倍 |
| ❌ 生命周期管理复杂 | 容易内存泄漏/悬空指针 |
| ❌ 无法高效实现 in-place | 功能受限 |
| ❌ 内存浪费 | 大量重复数据 |
| ❌ 无法实现内存池 | 分配效率低 |
| ❌ 设备管理混乱 | 难以支持多设备 |

### 方案 B：Storage/Tensor 分离（✅ 推荐）

```cpp
class Storage {
    std::byte* _memory;    // 管理内存
    Runtime& _runtime;     // 设备抽象
};

class Tensor {
    std::shared_ptr<Storage> _storage;  // 共享所有权
    TensorMeta _meta;                   // 元数据
    size_t _offset;                     // 偏移量
};
```

#### 优点

| 优势 | 效果 |
|------|------|
| ✅ 零拷贝视图操作 | O(1) 时间和空间 |
| ✅ 自动内存管理 | 安全，无泄漏 |
| ✅ 支持复杂操作 | 功能强大 |
| ✅ 设备抽象清晰 | 易于扩展 |
| ✅ 可实现内存池 | 高效分配 |
| ✅ 符合业界标准 | 与主流框架一致 |

---

## 实际代码示例

### 完整的生命周期演示

```cpp
#include "tensor.hpp"

void demonstrate_storage_sharing() {
    std::cout << "=== Storage 共享演示 ===" << std::endl;
    
    // 1. 创建原始张量
    auto t1 = Tensor::create({1000, 1000}, LLAISYS_DTYPE_F32);
    // Storage 引用计数 = 1
    // 分配了 1000*1000*4 = 4MB 内存
    std::cout << "t1 created, storage refcount = 1" << std::endl;
    
    // 2. 转置 - 零拷贝
    auto t2 = t1->permute({1, 0});
    // Storage 引用计数 = 2
    // 没有分配新内存！
    // t1: shape=[1000,1000], strides=[1000,1]
    // t2: shape=[1000,1000], strides=[1,1000]
    std::cout << "t2 (transpose) created, storage refcount = 2" << std::endl;
    std::cout << "No new memory allocated!" << std::endl;
    
    // 3. 切片 - 零拷贝
    auto t3 = t1->slice(0, 0, 500);
    // Storage 引用计数 = 3
    // 没有分配新内存！
    // t3: shape=[500,1000], strides=[1000,1], offset=0
    std::cout << "t3 (slice) created, storage refcount = 3" << std::endl;
    
    // 4. 验证共享内存
    std::cout << "\nMemory addresses:" << std::endl;
    std::cout << "t1 data: " << (void*)t1->data() << std::endl;
    std::cout << "t2 data: " << (void*)t2->data() << std::endl;
    std::cout << "t3 data: " << (void*)t3->data() << std::endl;
    // 所有地址相同！
    
    // 5. In-place 修改
    float* t1_data = reinterpret_cast<float*>(t1->data());
    t1_data[0] = 999.0f;
    
    float* t2_data = reinterpret_cast<float*>(t2->data());
    std::cout << "\nAfter modifying t1[0], t2[0] = " << t2_data[0] << std::endl;
    // 输出：999.0（因为共享内存）
    
    // 6. 释放 t1
    t1.reset();
    std::cout << "\nt1 released, storage refcount = 2" << std::endl;
    std::cout << "Memory NOT freed (t2, t3 still using it)" << std::endl;
    
    // 7. 释放 t2
    t2.reset();
    std::cout << "t2 released, storage refcount = 1" << std::endl;
    
    // 8. 释放 t3
    t3.reset();
    std::cout << "t3 released, storage refcount = 0" << std::endl;
    std::cout << "Storage destructor called, 4MB memory freed!" << std::endl;
}
```

### 性能对比测试

```cpp
#include <chrono>

void benchmark_zero_copy() {
    const size_t N = 1000;
    auto tensor = Tensor::create({N, N, N}, LLAISYS_DTYPE_F32);
    
    // 测试转置性能
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < 1000; i++) {
        auto transposed = tensor->permute({2, 1, 0});
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
        end - start
    ).count();
    
    std::cout << "1000 transpose operations: " << duration << " μs" << std::endl;
    std::cout << "Average per operation: " << duration / 1000.0 << " μs" << std::endl;
    // 输出：通常 < 1 μs per operation（零拷贝）
    // 如果需要拷贝 1GB 数据，每次操作需要 > 100ms（慢 100,000 倍）
}
```

---

## 核心哲学

### 分离关注点（Separation of Concerns）

```
┌─────────────────────────────────────────┐
│           Tensor (逻辑层)                │
│  - 形状 (shape)                          │
│  - 步幅 (strides)                        │
│  - 数据类型 (dtype)                      │
│  - 偏移量 (offset)                       │
│  职责：描述数据的"视图"                  │
└──────────────┬──────────────────────────┘
               │ 引用
               ↓
┌─────────────────────────────────────────┐
│          Storage (物理层)                │
│  - 内存指针 (_memory)                    │
│  - 内存大小 (_size)                      │
│  - 设备信息 (_runtime)                   │
│  职责：管理内存的生命周期                │
└─────────────────────────────────────────┘
```

### 设计原则

1. **单一职责原则**（Single Responsibility）
   - Storage：只管内存
   - Tensor：只管结构

2. **开闭原则**（Open-Closed）
   - 对扩展开放：易于添加新设备
   - 对修改封闭：不影响现有代码

3. **依赖倒置原则**（Dependency Inversion）
   - Tensor 依赖 Storage 接口，不依赖具体实现
   - Runtime 提供设备抽象

4. **性能优先**（Performance First）
   - 零拷贝是核心目标
   - 内存效率是关键指标

### 为什么这样设计？

> **"不是过度设计，而是经过实践检验的最佳实践"**

这种设计在深度学习领域已经被证明是：

- ✅ **最高效的**：零拷贝，O(1) 操作
- ✅ **最安全的**：自动内存管理，无悬空指针
- ✅ **最灵活的**：支持复杂的张量关系
- ✅ **最清晰的**：职责分明，易于理解
- ✅ **最标准的**：与 PyTorch/NumPy 一致

---

## 关键要点总结

### 三个核心概念

1. **Storage = 内存容器**
   - 管理原始内存（malloc/cudaMalloc）
   - 知道如何分配和释放
   - 通过 shared_ptr 共享所有权

2. **Tensor = 内存视图**
   - 只包含元数据（shape, strides, offset）
   - 通过 shared_ptr 引用 Storage
   - 多个 Tensor 可以共享同一个 Storage

3. **零拷贝操作**
   - transpose, slice, view, permute 都是 O(1)
   - 只改变元数据，不移动数据
   - 极大提升性能

### 学习建议

1. **理解 strides**：这是理解整个系统的关键
2. **调试技巧**：使用 `tensor->debug()` 观察内存共享
3. **对比学习**：与 PyTorch/NumPy 对比理解
4. **实践验证**：自己写代码验证内存共享

---

## 参考资料

### 相关文件

- `src/core/storage/storage.hpp` - Storage 类定义
- `src/core/storage/storage.cpp` - Storage 类实现
- `src/tensor/tensor.hpp` - Tensor 类定义
- `src/tensor/tensor.cpp` - Tensor 类实现
- `src/core/core.hpp` - storage_t 类型定义

### 扩展阅读

- [PyTorch Internals - Storage](http://blog.ezyang.com/2019/05/pytorch-internals/)
- [NumPy Internals - Array Interface](https://numpy.org/doc/stable/reference/arrays.interface.html)
- [Understanding Strides in NumPy](https://numpy.org/doc/stable/reference/arrays.ndarray.html#internal-memory-layout-of-an-ndarray)

---

**文档版本**：v1.0  
**最后更新**：2026-01-18  
**作者**：LLAISYS Learning Guide
