#pragma once

#include <arpa/inet.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <netinet/in.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace distributed
{

class TCPSocket
{
public:
    TCPSocket() : m_socket_fd(-1) {}

    explicit TCPSocket(int fd) : m_socket_fd(fd) {}

    ~TCPSocket()
    {
        if (m_socket_fd >= 0) { close(m_socket_fd); }
    }

    // Move constructor
    TCPSocket(TCPSocket &&other) noexcept : m_socket_fd(other.m_socket_fd) { other.m_socket_fd = -1; }

    // Move assignment
    TCPSocket &operator=(TCPSocket &&other) noexcept
    {
        if (this != &other)
        {
            if (m_socket_fd >= 0) { close(m_socket_fd); }
            m_socket_fd = other.m_socket_fd;
            other.m_socket_fd = -1;
        }
        return *this;
    }

    // Delete copy constructor and assignment
    TCPSocket(const TCPSocket &) = delete;
    TCPSocket &operator=(const TCPSocket &) = delete;

    void create()
    {
        m_socket_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (m_socket_fd < 0) { throw std::runtime_error("Failed to create socket"); }
    }

    void bind(const std::string &ip, uint16_t port)
    {
        struct sockaddr_in addr;
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = inet_addr(ip.c_str());

        if (::bind(m_socket_fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) < 0)
        {
            throw std::runtime_error("Failed to bind socket to " + ip + ":" + std::to_string(port));
        }
    }

    void listen(int backlog = 10)
    {
        if (::listen(m_socket_fd, backlog) < 0) { throw std::runtime_error("Failed to listen on socket"); }
    }

    TCPSocket accept()
    {
        struct sockaddr_in client_addr;
        socklen_t client_len = sizeof(client_addr);
        int client_fd = ::accept(m_socket_fd, reinterpret_cast<sockaddr *>(&client_addr), &client_len);
        if (client_fd < 0) { throw std::runtime_error("Failed to accept connection"); }
        return TCPSocket(client_fd);
    }

    void connect(const std::string &ip, uint16_t port)
    {
        struct sockaddr_in addr;
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = inet_addr(ip.c_str());

        if (::connect(m_socket_fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) < 0)
        {
            throw std::runtime_error("Failed to connect to " + ip + ":" + std::to_string(port));
        }
    }

    void send_all(const std::vector<uint8_t> &data)
    {
        size_t total_sent = 0;
        while (total_sent < data.size())
        {
            ssize_t sent = ::send(m_socket_fd, data.data() + total_sent, data.size() - total_sent, 0);
            if (sent < 0) { throw std::runtime_error("Failed to send data"); }
            total_sent += sent;
        }
    }

    std::vector<uint8_t> recv_all(size_t size)
    {
        std::vector<uint8_t> data(size);
        size_t total_received = 0;
        while (total_received < size)
        {
            ssize_t received = ::recv(m_socket_fd, data.data() + total_received, size - total_received, 0);
            if (received < 0)
            {
                if (errno == EAGAIN || errno == EWOULDBLOCK) { throw std::runtime_error("Socket receive timeout"); }
                throw std::runtime_error("Failed to receive data: " + std::string(strerror(errno)));
            }
            else if (received == 0) { throw std::runtime_error("Connection closed by peer"); }
            total_received += received;
        }
        return data;
    }

    void set_recv_timeout(int seconds, int microseconds = 0)
    {
        struct timeval tv;
        tv.tv_sec = seconds;
        tv.tv_usec = microseconds;
        if (setsockopt(m_socket_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) < 0) { throw std::runtime_error("Failed to set socket receive timeout"); }
    }

    int get_fd() const { return m_socket_fd; }

private:
    int m_socket_fd;
};

class TCPServer
{
public:
    TCPServer(const std::string &ip, uint16_t port)
    {
        m_socket.create();

        int opt = 1;
        setsockopt(m_socket.get_fd(), SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        m_socket.bind(ip, port);
        m_socket.listen();
    }

    TCPSocket accept() { return m_socket.accept(); }

private:
    TCPSocket m_socket;
};

class TCPClient
{
public:
    TCPClient(const std::string &ip, uint16_t port)
    {
        m_socket.create();
        m_socket.connect(ip, port);
    }

    void send(const std::vector<uint8_t> &data) { m_socket.send_all(data); }

    std::vector<uint8_t> recv(size_t size) { return m_socket.recv_all(size); }

    void set_timeout(int seconds) { m_socket.set_recv_timeout(seconds); }

private:
    TCPSocket m_socket;
};

}   // namespace distributed
