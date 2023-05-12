#pragma once

#include <memory>
#include "sched/entry/ze/ze_kernel.hpp"

class ze_command_t {
public:
    virtual const char* name() const = 0;
    virtual void ze_call() = 0;
    virtual ~ze_command_t(){};
};

using ze_commands_t = std::vector<std::unique_ptr<ze_command_t>>;

#define ZE_APPEND_CALL_TO_ENTRY(base_entry, command, params...) \
    ze_command::create<command>(base_entry->get_ze_commands(), params);

#define ZE_APPEND_CALL(command, params...) ZE_APPEND_CALL_TO_ENTRY(this, command, params);

namespace ze_command {

bool bypass_command_flag();

template <class CommandType, class... Arguments>
CommandType* create(const ze_commands_t& ze_commands, Arguments&&... args) {
    LOG_DEBUG("creating: ", CommandType::class_name(), " command");

    if (bypass_command_flag()) {
        auto cmd = std::make_unique<CommandType>(std::forward<Arguments>(args)...);
        cmd->ze_call();
        return nullptr;
    }
    else {
        auto& commands = const_cast<ze_commands_t&>(ze_commands);
        commands.emplace_back(std::make_unique<CommandType>(std::forward<Arguments>(args)...));
        CommandType* ret = static_cast<CommandType*>(commands.back().get());
        return ret;
    }
}

} // namespace ze_command

class ze_cmd_memory_copy : public ze_command_t {
    ze_command_list_handle_t command_list_handle{};
    void* dstptr{};
    void* srcptr{};
    size_t size{};
    ze_event_handle_t signal_event{};
    std::vector<ze_event_handle_t> wait_events{};

public:
    static constexpr const char* class_name() noexcept {
        return "ZECMD_MEMCPY";
    }
    const char* name() const override {
        return class_name();
    }

    ze_cmd_memory_copy() = delete;
    ze_cmd_memory_copy(ze_command_list_handle_t command_list_handle,
                       void* dstptr,
                       void* srcptr,
                       size_t size,
                       ze_event_handle_t signal_event,
                       const std::vector<ze_event_handle_t>& wait_events)
            : command_list_handle(command_list_handle),
              dstptr(dstptr),
              srcptr(srcptr),
              size(size),
              signal_event(signal_event),
              wait_events(wait_events) {}

    void ze_call() override;
};

class ze_cmd_launch_kernel : public ze_command_t {
    ze_command_list_handle_t command_list_handle{};
    ccl::ze::ze_kernel kernel;
    ze_event_handle_t signal_event{};
    std::vector<ze_event_handle_t> wait_events{};

public:
    static constexpr const char* class_name() noexcept {
        return "ZECMD_LAUNCH_KERNEL";
    }
    const char* name() const override {
        return class_name();
    }

    ze_cmd_launch_kernel() = delete;
    ze_cmd_launch_kernel(ze_command_list_handle_t command_list_handle,
                         ccl::ze::ze_kernel kernel,
                         ze_event_handle_t signal_event,
                         const std::vector<ze_event_handle_t>& wait_events)
            : command_list_handle(command_list_handle),
              kernel(std::move(kernel)),
              signal_event(signal_event),
              wait_events(wait_events) {}

    void ze_call() override;
};

class ze_cmd_barrier : public ze_command_t {
    ze_command_list_handle_t command_list_handle{};
    ze_event_handle_t signal_event{};
    std::vector<ze_event_handle_t> wait_events{};

public:
    static constexpr const char* class_name() noexcept {
        return "ZECMD_BARRIER";
    }
    const char* name() const override {
        return class_name();
    }

    ze_cmd_barrier() = delete;
    ze_cmd_barrier(ze_command_list_handle_t command_list_handle,
                   ze_event_handle_t signal_event,
                   const std::vector<ze_event_handle_t>& wait_events)
            : command_list_handle(command_list_handle),
              signal_event(signal_event),
              wait_events(wait_events) {}

    void ze_call() override;
};

class ze_cmd_wait_on_events : public ze_command_t {
    ze_command_list_handle_t command_list_handle{};
    std::vector<ze_event_handle_t> wait_events{};

public:
    static constexpr const char* class_name() noexcept {
        return "ZECMD_WAITONEVENTS";
    }
    const char* name() const override {
        return class_name();
    }

    ze_cmd_wait_on_events() = delete;
    ze_cmd_wait_on_events(ze_command_list_handle_t command_list_handle,
                          const std::vector<ze_event_handle_t>& wait_events)
            : command_list_handle(command_list_handle),
              wait_events(wait_events) {}

    void ze_call() override;
};

class ze_cmd_signal_event : public ze_command_t {
    ze_command_list_handle_t command_list_handle{};
    ze_event_handle_t hEvent{};

public:
    static constexpr const char* class_name() noexcept {
        return "ZECMD_SIGNALEVENT";
    }
    const char* name() const override {
        return class_name();
    }

    ze_cmd_signal_event() = delete;
    ze_cmd_signal_event(ze_command_list_handle_t command_list_handle, ze_event_handle_t hEvent)
            : command_list_handle(command_list_handle),
              hEvent(hEvent) {}

    void ze_call() override;
};
