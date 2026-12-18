#include "distributed/coordinator.hpp"
#include <iostream>
#include <string>

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " <config.yaml>" << std::endl;
        return 1;
    }

    std::string config_file = argv[1];

    try
    {
        distributed::Coordinator coordinator(config_file);
        coordinator.run();
    }
    catch (const std::exception &e)
    {
        std::cerr << "[Coordinator] Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
