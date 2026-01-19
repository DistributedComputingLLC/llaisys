// 存储类实现文件
#include "storage.hpp"

#include "../runtime/runtime.hpp"

namespace llaisys::core {
// Storage 构造函数
// 参数:
//   memory: 已分配的内存指针
//   size: 内存大小（字节数）
//   runtime: 关联的运行时对象引用
//   is_host: 是否为主机内存
Storage::Storage(std::byte *memory, size_t size, Runtime &runtime, bool is_host)
    : _memory(memory), _size(size), _runtime(runtime), _is_host(is_host) {}

// Storage 析构函数
// 通过运行时对象释放内存
// 这是 RAII（资源获取即初始化）模式的典型应用
// 当 Storage 对象销毁时，自动释放它管理的内存
Storage::~Storage() {
    _runtime.freeStorage(this);
}

// 获取内存指针
// 返回指向实际数据的字节指针
std::byte *Storage::memory() const {
    return _memory;
}

// 获取内存大小
// 返回以字节为单位的内存大小
size_t Storage::size() const {
    return _size;
}

// 获取存储的设备类型
// 如果是主机内存（固定内存），返回 CPU
// 否则返回运行时的设备类型（可能是 CPU 或 GPU）
llaisysDeviceType_t Storage::deviceType() const {
    if (isHost()) {
        return LLAISYS_DEVICE_CPU;
    } else {
        return _runtime.deviceType();
    }
}

// 获取存储的设备编号
// 如果是主机内存，返回 0
// 否则返回运行时的设备编号
int Storage::deviceId() const {
    if (isHost()) {
        return 0;
    } else {
        return _runtime.deviceId();
    }
}

// 检查是否为主机内存
// 主机内存（pinned memory）是固定在物理内存中的页，不会被操作系统换出
// 这种内存可以提供更快的 CPU-GPU 数据传输速度
bool Storage::isHost() const {
    return _is_host;
}
} // namespace llaisys::core