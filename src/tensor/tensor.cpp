// 张量类实现文件
// 这个文件实现了 Tensor 类的所有方法，Tensor 是深度学习框架中最核心的数据结构
#include "tensor.hpp"

#include "../utils.hpp"

#include <cstring>
#include <numeric>
#include <sstream>

namespace llaisys {

// Tensor 构造函数 (私有)
// 参数:
//   meta: 张量的元数据，包含数据类型、形状、步幅等信息
//   storage: 存储对象的智能指针，管理实际的内存空间
//   offset: 数据在存储中的偏移量（字节数），用于支持张量视图
Tensor::Tensor(TensorMeta meta, core::storage_t storage, size_t offset)
    : _meta(std::move(meta)), _storage(std::move(storage)), _offset(offset) {}

// 静态工厂方法：创建一个新的张量
// 这是创建张量的主要接口，会自动分配内存并初始化元数据
// 参数:
//   shape: 张量的形状，例如 {2, 3, 4} 表示一个 2x3x4 的三维张量
//   dtype: 数据类型，如 float32、int32 等
//   device_type: 设备类型，CPU 或 GPU
//   device: 设备编号，用于多 GPU 场景
// 返回:
//   tensor_t: 指向新创建张量的智能指针
tensor_t Tensor::create(const std::vector<size_t> &shape,
                        llaisysDataType_t dtype,
                        llaisysDeviceType_t device_type,
                        int device) {
    // 获取张量的维度数（例如 3 维张量 ndim_ = 3）
    size_t ndim_ = shape.size();
    
    // 计算步幅（strides）
    // 步幅表示在每个维度上移动一个单位时，在内存中需要跳过的元素数量
    // 例如对于形状 [2, 3, 4] 的张量，步幅为 [12, 4, 1]
    // 这是行优先（row-major）存储顺序，C/C++ 的默认方式
    std::vector<ptrdiff_t> strides(ndim_);
    size_t stride = 1;
    // 从最后一维向前遍历，最后一维步幅为 1（连续存储）
    for (size_t i = 1; i <= ndim_; i++) {
        strides[ndim_ - i] = stride;  // 设置当前维度的步幅，copy by value
        stride *= shape[ndim_ - i];   // 累乘，计算上一维的步幅
    }
    
    // 创建张量元数据对象
    TensorMeta meta{dtype, shape, strides};
    
    // 计算总元素数（就是所有维度的乘积）
    size_t total_elems = stride;
    
    // 获取单个元素的字节大小（如 float32 是 4 字节）
    size_t dtype_size = utils::dsize(dtype);

    // 根据设备类型分配内存
    // 如果要求 CPU 内存，但当前运行时不在 CPU 上，则分配固定的主机内存（pinned memory）
    // 固定内存可以加快 CPU-GPU 之间的数据传输
    if (device_type == LLAISYS_DEVICE_CPU && core::context().runtime().deviceType() != LLAISYS_DEVICE_CPU) {
        auto storage = core::context().runtime().allocateHostStorage(total_elems * dtype_size);
        return std::shared_ptr<Tensor>(new Tensor(meta, storage));
    } else {
        // 设置当前设备上下文
        core::context().setDevice(device_type, device);
        // 在设备上分配内存（可能是 CPU 或 GPU）
        auto storage = core::context().runtime().allocateDeviceStorage(total_elems * dtype_size);
        return std::shared_ptr<Tensor>(new Tensor(meta, storage));
    }
}

// 获取张量数据的指针（可修改版本）
// 返回: 指向张量实际数据的字节指针
std::byte *Tensor::data() {
    return _storage->memory() + _offset;
}

// 获取张量数据的指针（只读版本）
// 用于 const 对象，保证数据不会被修改
const std::byte *Tensor::data() const {
    return _storage->memory() + _offset;
}

// 获取张量的维度数
// 例如：标量是 0 维，向量是 1 维，矩阵是 2 维
size_t Tensor::ndim() const {
    return _meta.shape.size();
}

// 获取张量的形状
// 返回: 包含各维度大小的向量，如 [2, 3, 4] 表示 2x3x4 的张量
const std::vector<size_t> &Tensor::shape() const {
    return _meta.shape;
}

// 获取张量的步幅
// 步幅表示在每个维度上移动一个位置时，在内存中跳过的元素数
// 例如形状 [2, 3, 4] 的连续张量，步幅为 [12, 4, 1]
const std::vector<ptrdiff_t> &Tensor::strides() const {
    return _meta.strides;
}

// 获取张量的数据类型
// 返回: 数据类型枚举值，如 float32、int32 等
llaisysDataType_t Tensor::dtype() const {
    return _meta.dtype;
}

// 获取张量所在的设备类型
// 返回: CPU 或 GPU 等设备类型
llaisysDeviceType_t Tensor::deviceType() const {
    return _storage->deviceType();
}

// 获取张量所在的设备编号
// 在多 GPU 系统中，用于标识具体是哪个 GPU
int Tensor::deviceId() const {
    return _storage->deviceId();
}

// 获取张量的元素总数
// 通过将所有维度的大小相乘得到
// 例如形状 [2, 3, 4] 的张量有 2*3*4=24 个元素
size_t Tensor::numel() const {
    return std::accumulate(_meta.shape.begin(), _meta.shape.end(), size_t(1), std::multiplies<size_t>());
}

// 获取单个元素的字节大小
// 例如 float32 返回 4，double 返回 8
size_t Tensor::elementSize() const {
    return utils::dsize(_meta.dtype);
}

// 获取张量的描述信息
// 返回包含形状、步幅、数据类型等信息的字符串
// 用于调试和日志输出
std::string Tensor::info() const {
    std::stringstream ss;

    ss << "Tensor: "
       << "shape[ ";
    // 输出形状信息，例如: shape[ 2 3 4 ]
    for (auto s : this->shape()) {
        ss << s << " ";
    }
    ss << "] strides[ ";
    // 输出步幅信息，例如: strides[ 12 4 1 ]
    for (auto s : this->strides()) {
        ss << s << " ";
    }
    // 输出数据类型，例如: dtype=1 (对应某种数据类型的枚举值)
    ss << "] dtype=" << this->dtype();

    return ss.str();
}

// 递归打印张量数据的模板函数
// 使用递归方式处理多维张量，按维度逐层打印
// 参数:
//   data: 指向数据的指针
//   shape: 张量的形状
//   strides: 张量的步幅
//   dim: 当前处理的维度
template <typename T>
void print_data(const T *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, size_t dim) {
    // 如果到达最后一个维度（最内层），直接打印这一行的数据
    if (dim == shape.size() - 1) {
        for (size_t i = 0; i < shape[dim]; i++) {
            // 对于半精度类型（bf16, fp16），先转换为 float 再打印，以便阅读
            if constexpr (std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>) {
                std::cout << utils::cast<float>(data[i * strides[dim]]) << " ";
            } else {
                // 其他类型直接打印
                std::cout << data[i * strides[dim]] << " ";
            }
        }
        std::cout << std::endl;  // 一行数据打印完毕，换行
    } else if (dim < shape.size() - 1) {
        // 如果不是最后一维，递归处理下一维
        // 在当前维度上遍历，每次递归处理下一层
        for (size_t i = 0; i < shape[dim]; i++) {
            print_data(data + i * strides[dim], shape, strides, dim + 1);
        }
    }
}

// 调试打印函数：根据数据类型打印张量数据
// 这个函数会根据不同的数据类型，将字节指针转换为相应的类型指针，然后调用 print_data
// 参数:
//   data: 指向数据的字节指针
//   shape: 张量的形状
//   strides: 张量的步幅
//   dtype: 数据类型枚举值
void debug_print(const std::byte *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, llaisysDataType_t dtype) {
    // 根据数据类型进行类型转换并打印
    // reinterpret_cast 用于将字节指针转换为具体类型的指针
    switch (dtype) {
    case LLAISYS_DTYPE_BYTE:   // 字节类型
        return print_data(reinterpret_cast<const char *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_BOOL:   // 布尔类型
        return print_data(reinterpret_cast<const bool *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I8:     // 8 位有符号整数
        return print_data(reinterpret_cast<const int8_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I16:    // 16 位有符号整数
        return print_data(reinterpret_cast<const int16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I32:    // 32 位有符号整数
        return print_data(reinterpret_cast<const int32_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I64:    // 64 位有符号整数
        return print_data(reinterpret_cast<const int64_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U8:     // 8 位无符号整数
        return print_data(reinterpret_cast<const uint8_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U16:    // 16 位无符号整数
        return print_data(reinterpret_cast<const uint16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U32:    // 32 位无符号整数
        return print_data(reinterpret_cast<const uint32_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U64:    // 64 位无符号整数
        return print_data(reinterpret_cast<const uint64_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F16:    // 16 位浮点数（半精度）
        return print_data(reinterpret_cast<const fp16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F32:    // 32 位浮点数（单精度）
        return print_data(reinterpret_cast<const float *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F64:    // 64 位浮点数（双精度）
        return print_data(reinterpret_cast<const double *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_BF16:   // BFloat16（Brain Float16，Google 提出的 16 位浮点格式）
        return print_data(reinterpret_cast<const bf16_t *>(data), shape, strides, 0);
    default:
        // 如果遇到不支持的数据类型，抛出异常
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

// 调试函数：打印张量的完整信息和数据内容
// 这是一个非常有用的调试工具，可以查看张量的元数据和实际数据
void Tensor::debug() const {
    // 设置当前设备上下文，确保在正确的设备上操作
    core::context().setDevice(this->deviceType(), this->deviceId());
    
    // 同步设备，确保所有操作都已完成（特别是 GPU 上的异步操作）
    core::context().runtime().api()->device_synchronize();
    
    // 打印张量的基本信息（形状、步幅、数据类型等）
    std::cout << this->info() << std::endl;
    
    // 根据设备类型采取不同的处理方式
    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        // 如果数据在 CPU 上，可以直接访问和打印
        debug_print(this->data(), this->shape(), this->strides(), this->dtype());
    } else {
        // 如果数据在 GPU 上，需要先拷贝到 CPU 才能打印
        // 创建一个临时的 CPU 张量来存储数据
        auto tmp_tensor = create({this->_storage->size()}, this->dtype());
        
        // 从设备（GPU）拷贝数据到主机（CPU）
        // LLAISYS_MEMCPY_D2H 表示 Device to Host
        core::context().runtime().api()->memcpy_sync(
            tmp_tensor->data(),                      // 目标地址（CPU）
            this->data(),                            // 源地址（GPU）
            this->numel() * this->elementSize(),     // 拷贝的字节数
            LLAISYS_MEMCPY_D2H);                     // 拷贝方向
        
        // 打印临时张量的数据（现在在 CPU 上了）
        debug_print(tmp_tensor->data(), this->shape(), this->strides(), this->dtype());
    }
}

// 检查张量是否是连续存储的
// 连续存储意味着元素在内存中是紧密排列的，没有间隙
// 例如：经过 transpose、slice 等操作后，张量可能变成非连续的
// 返回: true 表示连续，false 表示非连续
bool Tensor::isContiguous() const {
    TO_BE_IMPLEMENTED();  // 待实现标记
    return true;
}

// 重排张量的维度（转置的一般化）
// 例如：对于形状 [2, 3, 4] 的张量，permute({2, 0, 1}) 会得到形状 [4, 2, 3]
// 这个操作只改变元数据（形状和步幅），不拷贝数据，所以很高效
// 参数:
//   order: 新的维度顺序，必须是 0 到 ndim-1 的排列
// 返回: 重排后的张量（与原张量共享存储）
tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

// 改变张量的形状视图（不拷贝数据）
// 与 reshape 不同，view 要求张量必须是连续的
// 例如：形状 [6] 的张量可以 view 成 [2, 3] 或 [3, 2]
// 参数:
//   shape: 新的形状，元素总数必须与原张量相同
// 返回: 新形状的张量（与原张量共享存储）
tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

// 在指定维度上切片
// 例如：对于形状 [2, 3, 4] 的张量，slice(1, 0, 2) 会得到形状 [2, 2, 4]
// 这个操作只改变元数据，不拷贝数据
// 参数:
//   dim: 要切片的维度
//   start: 起始索引（包含）
//   end: 结束索引（不包含）
// 返回: 切片后的张量（与原张量共享存储）
tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

// 从主机内存加载数据到张量
// 参数:
//   src_: 指向源数据的指针（必须在主机内存中）
void Tensor::load(const void *src_) {
    TO_BE_IMPLEMENTED();
}

// 将张量转换为连续存储
// 如果张量已经是连续的，可能直接返回自身
// 如果不是连续的，会分配新的内存并拷贝数据
// 返回: 连续存储的张量
tensor_t Tensor::contiguous() const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

// 改变张量的形状（可能需要拷贝数据）
// 与 view 不同，reshape 可以处理非连续张量，但可能会拷贝数据
// 参数:
//   shape: 新的形状，元素总数必须与原张量相同
// 返回: 新形状的张量
tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

// 将张量转移到指定设备
// 例如：将 CPU 上的张量转移到 GPU，或反之
// 参数:
//   device_type: 目标设备类型（CPU 或 GPU）
//   device: 目标设备编号（默认 -1 表示使用当前设备）
// 返回: 在目标设备上的张量
tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

} // namespace llaisys
