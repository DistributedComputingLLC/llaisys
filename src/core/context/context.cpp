// 上下文类实现文件
#include "context.hpp"
#include "../../utils.hpp"
#include <thread>

namespace llaisys::core {

// Context 构造函数
// 初始化所有可用的设备，并激活第一个可用的设备
Context::Context() {
    // 收集所有设备类型，将 CPU 放在最后
    // 这样优先使用 GPU，如果没有 GPU 才使用 CPU
    std::vector<llaisysDeviceType_t> device_typs;
    for (int i = 1; i < LLAISYS_DEVICE_TYPE_COUNT; i++) {
        device_typs.push_back(static_cast<llaisysDeviceType_t>(i));
    }
    device_typs.push_back(LLAISYS_DEVICE_CPU);  // CPU 作为后备选项

    // 为每种设备类型创建运行时对象
    // 优先激活第一个可用的设备（通常是 GPU 0）
    // 如果没有其他设备可用，则激活 CPU
    for (auto device_type : device_typs) {
        // 获取该设备类型的 API
        const LlaisysRuntimeAPI *api_ = llaisysGetRuntimeAPI(device_type);
        
        // 查询该类型有多少个设备
        // 例如：对于 GPU，这会返回系统中 GPU 的数量
        int device_count = api_->get_device_count();
        
        // 为该类型的所有设备预分配运行时数组
        std::vector<Runtime *> runtimes_(device_count);
        
        for (int device_id = 0; device_id < device_count; device_id++) {
            // 只创建和激活第一个可用的设备
            // 其他设备会在需要时延迟创建（lazy initialization）
            if (_current_runtime == nullptr) {
                auto runtime = new Runtime(device_type, device_id);
                runtime->_activate();  // 激活该设备
                runtimes_[device_id] = runtime;
                _current_runtime = runtime;  // 设置为当前活动设备
            }
        }
        // 将该类型的运行时数组添加到映射表
        _runtime_map[device_type] = runtimes_;
    }
}

// Context 析构函数
// 按正确的顺序清理所有运行时对象
Context::~Context() {
    // 先销毁当前运行时
    // 因为它处于活动状态，可以直接销毁
    delete _current_runtime;

    // 遍历所有设备类型和设备
    for (auto &runtime_entry : _runtime_map) {
        std::vector<Runtime *> runtimes = runtime_entry.second;
        for (auto runtime : runtimes) {
            // 只销毁非空且不是当前运行时的对象（避免重复删除）
            if (runtime != nullptr && runtime != _current_runtime) {
                // 在销毁前激活该运行时
                // 这样可以确保在正确的设备上下文中清理资源
                runtime->_activate();
                delete runtime;
            }
        }
        runtimes.clear();
    }
    
    // 清理指针和映射表
    _current_runtime = nullptr;
    _runtime_map.clear();
}

// 设置当前设备
// 如果请求的设备与当前设备不同，则切换设备
// 参数:
//   device_type: 目标设备类型
//   device_id: 目标设备编号
void Context::setDevice(llaisysDeviceType_t device_type, int device_id) {
    // 检查是否需要切换设备
    // 如果请求的设备已经是当前设备，则什么都不做
    if (_current_runtime == nullptr || 
        _current_runtime->deviceType() != device_type || 
        _current_runtime->deviceId() != device_id) {
        
        // 获取目标设备类型的运行时数组
        auto runtimes = _runtime_map[device_type];
        
        // 验证设备 ID 是否有效
        CHECK_ARGUMENT((size_t)device_id < runtimes.size() && device_id >= 0, 
                      "invalid device id");
        
        // 停用当前运行时
        if (_current_runtime != nullptr) {
            _current_runtime->_deactivate();
        }
        
        // 如果目标设备的运行时还未创建，则创建它
        // 这是延迟初始化策略：只在需要时才创建
        if (runtimes[device_id] == nullptr) {
            runtimes[device_id] = new Runtime(device_type, device_id);
        }
        
        // 激活目标设备的运行时
        runtimes[device_id]->_activate();
        _current_runtime = runtimes[device_id];
    }
}

// 获取当前运行时
// 返回当前活动设备的运行时对象引用
Runtime &Context::runtime() {
    // 确保有活动的运行时
    ASSERT(_current_runtime != nullptr, 
           "No runtime is activated, please call setDevice() first.");
    return *_current_runtime;
}

// 全局 API：获取线程局部的上下文对象
// 这是一个线程安全的单例实现
// 每个线程都有自己独立的 Context 实例
// 
// 使用 thread_local 关键字：
//   - 每个线程第一次调用时创建自己的 Context
//   - 线程结束时自动销毁
//   - 不同线程之间互不干扰
Context &context() {
    thread_local Context thread_context;
    return thread_context;
}

} // namespace llaisys::core
