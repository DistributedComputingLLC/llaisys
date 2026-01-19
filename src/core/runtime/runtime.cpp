#include "runtime.hpp"

#include "../../device/runtime_api.hpp"
#include "../allocator/naive_allocator.hpp"

namespace llaisys::core {
// Runtime 构造函数
// 初始化运行时环境，包括获取 API、创建流和分配器
// 参数:
//   device_type: 设备类型（CPU 或 GPU）
//   device_id: 设备编号（对于多 GPU 系统）
Runtime::Runtime(llaisysDeviceType_t device_type, int device_id)
    : _device_type(device_type), _device_id(device_id), _is_active(false) {
    // 获取对应设备类型的运行时 API 函数表
    // 例如：对于 GPU，这会返回 CUDA API 的封装
    _api = llaisys::device::getRuntimeAPI(_device_type);
    
    // 创建一个流（stream）
    // 流允许异步执行操作，提高并发性
    _stream = _api->create_stream();
    
    // 创建内存分配器
    // NaiveAllocator 是一个简单的分配器实现
    // 在实际应用中可以替换为更高效的分配器（如内存池）
    _allocator = new allocators::NaiveAllocator(_api);
}

// Runtime 析构函数
// 清理所有运行时资源
Runtime::~Runtime() {
    // 检查运行时是否处于非活动状态
    // 如果运行时还在活动状态就销毁，可能表示有 bug
    if (!_is_active) {
        std::cerr << "Mallicious destruction of inactive runtime." << std::endl;
    }
    
    // 删除内存分配器
    delete _allocator;
    _allocator = nullptr;
    
    // 销毁流
    _api->destroy_stream(_stream);
    
    // 清空 API 指针
    _api = nullptr;
}

// 激活运行时
// 将此设备设置为当前设备
// 在多 GPU 系统中，需要先激活对应的 GPU 才能在上面执行操作
void Runtime::_activate() {
    _api->set_device(_device_id);
    _is_active = true;
}

// 停用运行时
// 标记运行时为非活动状态
void Runtime::_deactivate() {
    _is_active = false;
}

// 检查运行时是否处于活动状态
// 只有活动状态的运行时才能执行操作
bool Runtime::isActive() const {
    return _is_active;
}

// 获取设备类型
llaisysDeviceType_t Runtime::deviceType() const {
    return _device_type;
}

// 获取设备编号
int Runtime::deviceId() const {
    return _device_id;
}

// 获取底层运行时 API
// 返回包含所有底层函数（如内存分配、数据拷贝等）的函数表
const LlaisysRuntimeAPI *Runtime::api() const {
    return _api;
}

// 分配设备内存
// 在 GPU 或 CPU 上分配指定大小的内存
// 参数:
//   size: 要分配的内存大小（字节数）
// 返回:
//   Storage 对象的智能指针
storage_t Runtime::allocateDeviceStorage(size_t size) {
    // 通过分配器分配内存
    // 第四个参数 false 表示这不是主机内存
    return std::shared_ptr<Storage>(new Storage(_allocator->allocate(size), size, *this, false));
}

// 分配主机固定内存
// 固定内存（pinned memory）不会被操作系统换出到磁盘
// 这使得 GPU 可以通过 DMA 直接访问，加快数据传输
// 参数:
//   size: 要分配的内存大小（字节数）
// 返回:
//   Storage 对象的智能指针
storage_t Runtime::allocateHostStorage(size_t size) {
    // 直接调用 API 的主机内存分配函数
    // 第四个参数 true 表示这是主机内存
    return std::shared_ptr<Storage>(new Storage((std::byte *)_api->malloc_host(size), size, *this, true));
}

// 释放存储
// 根据存储类型（主机或设备）调用相应的释放函数
// 参数:
//   storage: 要释放的存储对象指针
void Runtime::freeStorage(Storage *storage) {
    if (storage->isHost()) {
        // 释放主机固定内存
        _api->free_host(storage->memory());
    } else {
        // 释放设备内存（通过分配器）
        _allocator->release(storage->memory());
    }
}

// 获取当前流
// 流（stream）是 CUDA 中的概念，允许异步执行操作
// 所有在同一个流中的操作按顺序执行，不同流中的操作可以并发
llaisysStream_t Runtime::stream() const {
    return _stream;
}

// 同步流
// 阻塞当前线程，直到流中的所有操作都完成
// 在调试时很有用，可以确保所有操作都已执行完毕
void Runtime::synchronize() const {
    _api->stream_synchronize(_stream);
}

} // namespace llaisys::core
