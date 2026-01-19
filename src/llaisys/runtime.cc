// C API 包装层：运行时管理
// 提供运行时环境的配置和管理接口
#include "llaisys/runtime.h"
#include "../core/context/context.hpp"
#include "../device/runtime_api.hpp"

// 设置当前上下文的运行时环境
// 这个函数会切换当前的执行设备
// 参数:
//   device_type: 设备类型（CPU 或 GPU）
//   device_id: 设备编号（对于多 GPU 系统，指定使用哪个 GPU）
// 
// 使用场景:
//   在执行操作前，需要先设置正确的设备上下文
//   例如：要在 GPU 0 上执行运算，需要先调用此函数
__C void llaisysSetContextRuntime(llaisysDeviceType_t device_type, int device_id) {
    llaisys::core::context().setDevice(device_type, device_id);
}

// 获取指定设备类型的运行时 API 集合
// 返回一个包含所有底层运行时函数的结构体指针
// 参数:
//   device_type: 设备类型（CPU 或 GPU）
// 返回:
//   指向运行时 API 函数表的指针
//   该结构体包含内存分配、数据拷贝、设备同步等底层操作
// 
// 使用场景:
//   当需要直接调用底层 API（如 CUDA API）时使用
//   一般用户不需要直接调用，框架会自动管理
__C const LlaisysRuntimeAPI *llaisysGetRuntimeAPI(llaisysDeviceType_t device_type) {
    return llaisys::device::getRuntimeAPI(device_type);
}