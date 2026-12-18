#include "distributed/worker.hpp"
#include <iostream>
#include <string>

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: " << argv[0] << " <ip> <port>" << std::endl;
        return 1;
    }

    std::string ip = argv[1];
    uint16_t port = std::stoi(argv[2]);

    try
    {
        distributed::Worker worker(ip, port);
        worker.run();
    }
    catch (const std::exception &e)
    {
        std::cerr << "[Worker] Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
