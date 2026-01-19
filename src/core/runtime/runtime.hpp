// 运行时类头文件
// Runtime 类管理设备上下文和资源分配
// 它封装了底层的设备 API（如 CUDA），提供统一的接口
#pragma once
#include "../core.hpp"

#include "../../device/runtime_api.hpp"
#include "../allocator/allocator.hpp"

namespace llaisys::core {
// Runtime 类：管理设备运行时环境
// 每个设备（CPU 或 GPU）都有一个对应的 Runtime 对象
// 负责：
//   1. 设备初始化和上下文管理
//   2. 内存分配和释放
//   3. 流（stream）管理（用于异步执行）
class Runtime {
private:
    llaisysDeviceType_t _device_type;    // 设备类型（CPU 或 GPU）
    int _device_id;                      // 设备编号
    const LlaisysRuntimeAPI *_api;       // 指向运行时 API 函数表的指针
    MemoryAllocator *_allocator;         // 内存分配器（负责设备内存管理）
    bool _is_active;                     // 标记运行时是否处于活动状态
    void _activate();                    // 激活运行时（设置为当前设备）
    void _deactivate();                  // 停用运行时
    llaisysStream_t _stream;             // CUDA 流（或其他设备的等价物）
    
    // 私有构造函数，只能由 Context 创建
    Runtime(llaisysDeviceType_t device_type, int device_id);

public:
    friend class Context;  // 允许 Context 访问私有成员

    // 析构函数：清理资源
    ~Runtime();

    // 禁止拷贝
    // Runtime 管理底层资源，拷贝会导致资源管理问题
    Runtime(const Runtime &) = delete;
    Runtime &operator=(const Runtime &) = delete;

    // 禁止移动
    // 同样是为了避免资源管理问题
    Runtime(Runtime &&) = delete;
    Runtime &operator=(Runtime &&) = delete;

    // 获取设备类型
    llaisysDeviceType_t deviceType() const;
    
    // 获取设备编号
    int deviceId() const;
    
    // 检查运行时是否处于活动状态
    bool isActive() const;

    // 获取底层运行时 API（如 CUDA API）
    const LlaisysRuntimeAPI *api() const;

    // 分配设备内存（GPU 或 CPU）
    // 返回 Storage 对象的智能指针
    storage_t allocateDeviceStorage(size_t size);
    
    // 分配主机固定内存（pinned memory）
    // 用于加速 CPU-GPU 数据传输
    storage_t allocateHostStorage(size_t size);
    
    // 释放存储
    // 根据存储类型调用相应的释放函数
    void freeStorage(Storage *storage);

    // 获取当前流（stream）
    // 流用于异步执行，允许并发操作
    llaisysStream_t stream() const;
    
    // 同步流（等待所有操作完成）
    // 在调试或需要确保操作完成时使用
    void synchronize() const;
};
} // namespace llaisys::core
