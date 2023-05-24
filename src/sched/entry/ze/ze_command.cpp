#include "sched/entry/factory/entry_factory.hpp"
#include "sched/entry/ze/ze_primitives.hpp"
#include "sched/entry/ze/ze_command.hpp"
#include "common/global/global.hpp"

namespace ze_command {

bool bypass_command_flag() {
    return ccl::global_data::env().enable_ze_cmd_bypass;
}

} // namespace ze_command

void ze_cmd_memory_copy::ze_call() {
    ZE_CALL(zeCommandListAppendMemoryCopy,
            (command_list_handle, //ze_command_list_handle_t command_list_handle,
             dstptr, //void *dstptr,
             srcptr, //const void *srcptr,
             size, //size_t size,
             signal_event, //ze_event_handle_t signal_event,
             wait_events.size(), //uint32_t numwait_events,
             wait_events.data() //ze_event_handle_t *phwait_events);
             ));
}

void ze_cmd_launch_kernel::ze_call() {
    kernel.actually_call_ze(command_list_handle, signal_event, wait_events);
}

void ze_cmd_barrier::ze_call() {
    ZE_CALL(zeCommandListAppendBarrier,
            (command_list_handle, //ze_command_list_handle_t command_list_handle,
             signal_event, //ze_event_handle_t signal_event,
             wait_events.size(), //uint32_t numwait_events,
             wait_events.data() //ze_event_handle_t *phwait_events)
             ));
}

void ze_cmd_wait_on_events::ze_call() {
    ZE_CALL(zeCommandListAppendWaitOnEvents,
            (command_list_handle, //ze_command_list_handle_t command_list_handle,
             wait_events.size(), //uint32_t numwait_events,
             wait_events.data() //ze_event_handle_t *phwait_events)
             ));
}

void ze_cmd_signal_event::ze_call() {
    ZE_CALL(zeCommandListAppendSignalEvent,
            (command_list_handle, //ze_command_list_handle_t command_list_handle,
             hEvent));
}
