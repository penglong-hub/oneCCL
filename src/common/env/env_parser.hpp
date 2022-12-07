#pragma once
#include "common/env/env.hpp"

namespace ccl {

class env_parser {
public:
    template <class T>
    int env_2_type(const char* env_name, T& val) {
        const char* env_val = getenv(env_name);
        if (env_val) {
            std::stringstream ss;
            ss << env_val;
            ss >> val;
            return 1;
        }
        return 0;
    }

    template <class T>
    int env_2_enum(const char* env_name, const std::map<T, std::string>& values, T& val) {
        const char* env_val = getenv(env_name);
        if (env_val) {
            val = enum_by_str(env_name, values, env_val);
            return 1;
        }
        return 0;
    }

    template <class T>
    int env_2_topo(const char* env_name, const std::map<T, std::string>& values, T& val) {
        int status = 0;
        char* env_to_parse = getenv(env_name);
        if (env_to_parse) {
            std::string const env_str(env_to_parse);
            if (env_str.find(std::string(topo_manager::card_domain_name)) != std::string::npos &&
                env_str.find(std::string(topo_manager::plane_domain_name)) != std::string::npos) {
                val = topo_color_mode::env;
                status = 1;
            }
            else {
                status = env_2_enum(env_name, values, val);
            }
        }
        return status;
    }

    void env_2_atl_transport(std::map<ccl_atl_transport, std::string> const& atl_transport_names,
                             ccl_atl_transport& atl_transport);

private:
    template <class T>
    static T enum_by_str(const std::string& env_name,
                         const std::map<T, std::string>& e2s_map,
                         std::string str) {
        std::transform(str.begin(), str.end(), str.begin(), ::tolower);
        for (const auto& pair : e2s_map) {
            if (!str.compare(pair.second)) {
                return pair.first;
            }
        }

        std::vector<std::string> values;
        std::transform(e2s_map.begin(),
                       e2s_map.end(),
                       std::back_inserter(values),
                       [](const typename std::map<T, std::string>::value_type& pair) {
                           return pair.second;
                       });

        std::string expected_values;
        for (size_t idx = 0; idx < values.size(); idx++) {
            expected_values += values[idx];
            if (idx != values.size() - 1)
                expected_values += ", ";
        }

        CCL_THROW(env_name, ": unexpected value: ", str, ", expected values: ", expected_values);
    }
};

} // ns ccl
