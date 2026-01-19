// C API 包装层：为 Python 等语言提供 C 接口
// 这个文件将 C++ 的 Tensor 类包装成 C 风格的函数
// 因为 C 有更好的跨语言兼容性（C++ 的名称修饰会导致问题）
#include "llaisys_tensor.hpp"

#include <vector>

__C {  // __C 宏确保这些函数使用 C 链接规范（extern "C"）
    
    // 创建张量的 C API
    // 参数:
    //   shape: 指向形状数组的指针（C 风格数组）
    //   ndim: 维度数（shape 数组的长度）
    //   dtype: 数据类型
    //   device_type: 设备类型
    //   device_id: 设备编号
    // 返回: 张量的 C 句柄（实际上是指向 LlaisysTensor 结构的指针）
    llaisysTensor_t tensorCreate(
        size_t * shape,
        size_t ndim,
        llaisysDataType_t dtype,
        llaisysDeviceType_t device_type,
        int device_id) {
        // 将 C 风格数组转换为 C++ vector
        std::vector<size_t> shape_vec(shape, shape + ndim);
        // 调用 C++ API 创建张量，并包装在 LlaisysTensor 结构中
        return new LlaisysTensor{llaisys::Tensor::create(shape_vec, dtype, device_type, device_id)};
    }

    // 销毁张量的 C API
    // 释放张量占用的内存
    void tensorDestroy(
        llaisysTensor_t tensor) {
        delete tensor;  // 删除 LlaisysTensor 对象（智能指针会自动释放实际的张量）
    }

    // 获取张量数据指针的 C API
    // 返回: 指向张量数据的 void 指针
    void *tensorGetData(
        llaisysTensor_t tensor) {
        return tensor->tensor->data();
    }

    // 获取张量维度数的 C API
    // 返回: 维度数（0 表示标量，1 表示向量，2 表示矩阵，以此类推）
    size_t tensorGetNdim(
        llaisysTensor_t tensor) {
        return tensor->tensor->ndim();
    }

    // 获取张量形状的 C API
    // 参数:
    //   tensor: 张量句柄
    //   shape: 输出参数，预分配的数组，用于存储形状
    //          调用者需要确保数组足够大（至少 ndim 个元素）
    void tensorGetShape(
        llaisysTensor_t tensor,
        size_t * shape) {
        // 将 C++ vector 拷贝到 C 数组
        std::copy(tensor->tensor->shape().begin(), tensor->tensor->shape().end(), shape);
    }

    // 获取张量步幅的 C API
    // 参数:
    //   tensor: 张量句柄
    //   strides: 输出参数，预分配的数组，用于存储步幅
    void tensorGetStrides(
        llaisysTensor_t tensor,
        ptrdiff_t * strides) {
        // 将 C++ vector 拷贝到 C 数组
        std::copy(tensor->tensor->strides().begin(), tensor->tensor->strides().end(), strides);
    }

    // 获取张量数据类型的 C API
    llaisysDataType_t tensorGetDataType(
        llaisysTensor_t tensor) {
        return tensor->tensor->dtype();
    }

    // 获取张量所在设备类型的 C API
    llaisysDeviceType_t tensorGetDeviceType(
        llaisysTensor_t tensor) {
        return tensor->tensor->deviceType();
    }

    // 获取张量所在设备编号的 C API
    int tensorGetDeviceId(
        llaisysTensor_t tensor) {
        return tensor->tensor->deviceId();
    }

    // 调试打印张量的 C API
    // 会打印张量的元数据和完整数据内容
    void tensorDebug(
        llaisysTensor_t tensor) {
        tensor->tensor->debug();
    }

    // 检查张量是否连续存储的 C API
    // 返回: 1 表示连续，0 表示非连续
    //       使用 uint8_t 作为 C 的布尔类型（C 没有标准的 bool 类型）
    uint8_t tensorIsContiguous(
        llaisysTensor_t tensor) {
        return uint8_t(tensor->tensor->isContiguous());
    }

    // 从主机内存加载数据到张量的 C API
    // 参数:
    //   tensor: 目标张量
    //   data: 源数据指针（必须在主机内存中）
    void tensorLoad(
        llaisysTensor_t tensor,
        const void *data) {
        tensor->tensor->load(data);
    }

    // 改变张量形状视图的 C API（不拷贝数据）
    // 参数:
    //   tensor: 原始张量
    //   shape: 新形状数组
    //   ndim: 新形状的维度数
    // 返回: 新的张量句柄（与原张量共享数据）
    llaisysTensor_t tensorView(
        llaisysTensor_t tensor,
        size_t * shape,
        size_t ndim) {
        std::vector<size_t> shape_vec(shape, shape + ndim);
        return new LlaisysTensor{tensor->tensor->view(shape_vec)};
    }

    // 重排张量维度的 C API（类似转置）
    // 参数:
    //   tensor: 原始张量
    //   order: 维度重排顺序（必须是 0 到 ndim-1 的排列）
    // 返回: 重排后的张量（与原张量共享数据）
    llaisysTensor_t tensorPermute(
        llaisysTensor_t tensor,
        size_t * order) {
        std::vector<size_t> order_vec(order, order + tensor->tensor->ndim());
        return new LlaisysTensor{tensor->tensor->permute(order_vec)};
    }

    // 在指定维度上切片的 C API
    // 参数:
    //   tensor: 原始张量
    //   dim: 要切片的维度
    //   start: 起始索引（包含）
    //   end: 结束索引（不包含）
    // 返回: 切片后的张量（与原张量共享数据）
    llaisysTensor_t tensorSlice(
        llaisysTensor_t tensor,
        size_t dim,
        size_t start,
        size_t end) {
        return new LlaisysTensor{tensor->tensor->slice(dim, start, end)};
    }
}
