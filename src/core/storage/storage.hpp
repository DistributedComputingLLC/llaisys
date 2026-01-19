// 存储类头文件
// Storage 类负责管理张量的底层内存
// 它是内存的抽象，封装了设备内存和主机内存的分配和释放
#pragma once
#include "llaisys.h"

#include "../core.hpp"

#include <memory>

namespace llaisys::core {
// Storage 类：管理张量的实际内存
// 每个 Tensor 都包含一个 Storage 对象，多个 Tensor 可以共享同一个 Storage
// 这允许高效的视图操作（如 slice、view）而无需拷贝数据
class Storage {
private:
    std::byte *_memory;    // 指向实际内存的指针
    size_t _size;          // 内存大小（字节数）
    Runtime &_runtime;     // 关联的运行时对象（用于释放内存）
    bool _is_host;         // 标记是否为主机内存（true）还是设备内存（false）
    
    // 私有构造函数，只能由 Runtime 类创建
    Storage(std::byte *memory, size_t size, Runtime &runtime, bool is_host);

public:
    friend class Runtime;  // 允许 Runtime 访问私有成员
    
    // 析构函数：自动释放内存
    ~Storage();

    // 获取内存指针
    std::byte *memory() const;
    
    // 获取内存大小（字节数）
    size_t size() const;
    
    // 获取存储所在的设备类型（CPU 或 GPU）
    llaisysDeviceType_t deviceType() const;
    
    // 获取存储所在的设备编号
    int deviceId() const;
    
    // 检查是否为主机内存（固定内存，用于 CPU-GPU 传输）
    bool isHost() const;
};

}; // namespace llaisys::core
