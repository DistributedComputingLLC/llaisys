// 上下文类头文件
// Context 类管理整个框架的全局状态
// 它是一个单例模式的变体（每个线程一个实例）
#pragma once

#include "llaisys.h"

#include "../core.hpp"

#include "../runtime/runtime.hpp"

#include <unordered_map>
#include <vector>

namespace llaisys::core {
// Context 类：管理所有运行时环境的全局上下文
// 这是一个线程局部的单例，每个线程都有自己的 Context 实例
// 
// 职责：
//   1. 管理所有设备的运行时对象
//   2. 跟踪当前活动的设备
//   3. 提供设备切换功能
//
// 设计模式：
//   - 单例模式（线程局部）：通过 context() 全局函数访问
//   - 禁止拷贝和移动：避免资源管理问题
class Context {
private:
    // 运行时对象的映射表
    // 键：设备类型（CPU、GPU 等）
    // 值：该类型下所有设备的运行时对象数组
    // 例如：LLAISYS_DEVICE_GPU -> [GPU0_Runtime, GPU1_Runtime, ...]
    std::unordered_map<llaisysDeviceType_t, std::vector<Runtime *>> _runtime_map;
    
    // 当前活动的运行时对象指针
    // 所有操作默认在这个设备上执行
    Runtime *_current_runtime;
    
    // 私有构造函数（单例模式）
    Context();

public:
    // 析构函数：清理所有运行时对象
    ~Context();

    // 禁止拷贝
    // Context 管理全局资源，拷贝会导致多个对象管理同一资源
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;

    // 禁止移动
    // 同样是为了避免资源管理问题
    Context(Context &&) = delete;
    Context &operator=(Context &&) = delete;

    // 设置当前设备
    // 切换到指定的设备，后续操作将在该设备上执行
    // 参数:
    //   device_type: 设备类型（CPU 或 GPU）
    //   device_id: 设备编号（对于多 GPU 系统）
    void setDevice(llaisysDeviceType_t device_type, int device_id);
    
    // 获取当前活动的运行时对象
    // 返回当前设备的运行时引用
    Runtime &runtime();

    // 声明全局访问函数为友元
    // 允许 context() 函数访问私有构造函数
    friend Context &context();
};
} // namespace llaisys::core
