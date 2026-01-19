// 张量类头文件
// 定义了 Tensor 类及其相关结构
#pragma once
#include "../core/llaisys_core.hpp"

#include <vector>
namespace llaisys {
class Tensor;
// tensor_t 是 Tensor 的智能指针类型别名
// 使用智能指针可以自动管理内存，避免内存泄漏
using tensor_t = std::shared_ptr<Tensor>;

// 张量元数据结构
// 包含描述张量的所有元信息，但不包含实际数据
// vector 动态数组
// size_t 无符号整数类型，用于表示大小
struct TensorMeta {
    llaisysDataType_t dtype;           // 数据类型（如 float32, int32 等）
    std::vector<size_t> shape;         // 形状：各维度的大小，如 [2, 3, 4]
    std::vector<ptrdiff_t> strides;    // 步幅：每个维度移动一个位置时跳过的元素数，不是字节数
                                       // 例如对于形状 [2, 3, 4] 的张量，步幅为 [12, 4, 1]
                                       // 这是行优先（row-major）存储顺序，C/C++ 的默认方式
};

// Tensor 类：深度学习框架的核心数据结构
// 类似于 PyTorch 的 Tensor 或 NumPy 的 ndarray
class Tensor {
private:
    TensorMeta _meta;          // 张量的元数据（类型、形状、步幅）
    core::storage_t _storage;  // 存储对象的智能指针，管理实际的内存
    size_t _offset;            // 数据在存储中的偏移量（字节数）
    
    // 私有构造函数，只能通过 create 静态方法创建张量
    Tensor(TensorMeta meta, core::storage_t storage, size_t offset = 0);

public:
    // 静态工厂方法：创建新张量
    // 这是创建张量的推荐方式
    static tensor_t create(
        const std::vector<size_t> &shape,                   // 张量形状
        llaisysDataType_t dtype,                            // 数据类型
        llaisysDeviceType_t device_type = LLAISYS_DEVICE_CPU,  // 设备类型（默认 CPU）
        int device = 0);                                     // 设备编号（默认 0）
    
    ~Tensor() = default;  // 默认析构函数（智能指针会自动释放内存）
    
    // ========== 信息查询接口 ==========
    std::byte *data();                          // 获取数据指针（可修改）
    const std::byte *data() const;              // 获取数据指针（只读）
    size_t ndim() const;                        // 获取维度数
    const std::vector<size_t> &shape() const;   // 获取形状
    const std::vector<ptrdiff_t> &strides() const;  // 获取步幅
    llaisysDataType_t dtype() const;            // 获取数据类型
    llaisysDeviceType_t deviceType() const;     // 获取设备类型
    int deviceId() const;                       // 获取设备编号
    size_t numel() const;                       // 获取元素总数
    size_t elementSize() const;                 // 获取单个元素的字节大小

    std::string info() const;                   // 获取张量的描述字符串
    void debug() const;                         // 打印调试信息（包含完整数据）

    bool isContiguous() const;                  // 检查是否连续存储

    // ========== 元数据变换操作 ==========
    // 这些操作只改变张量的"视图"，不拷贝数据，因此非常高效
    tensor_t permute(const std::vector<size_t> &order) const;  // 重排维度（转置的推广）
    tensor_t slice(size_t dim, size_t start, size_t end) const;  // 在某个维度上切片
    tensor_t view(const std::vector<size_t> &shape) const;      // 改变形状视图

    // ========== 数据加载 ==========
    void load(const void *src);  // 从主机内存加载数据

    // ========== 高级功能 ==========
    tensor_t contiguous() const;  // 转换为连续存储（可能拷贝数据）
    tensor_t reshape(const std::vector<size_t> &shape) const;  // 改变形状（可能拷贝数据）
    tensor_t to(llaisysDeviceType_t device_type, int device = -1) const;  // 转移到其他设备
};

} // namespace llaisys
