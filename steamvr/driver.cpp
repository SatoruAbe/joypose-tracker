#include <winsock2.h>
#include <openvr_driver.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#pragma comment(lib, "Ws2_32.lib")

using namespace vr;
using Clock = std::chrono::steady_clock;
struct Sample { unsigned valid; float xyz[3], xyzw[4]; };
struct Controls { unsigned buttons; float x, y; };
struct Packet { char magic[4]; Sample devices[3]; Controls hands[2]; };
static_assert(sizeof(Packet) == 124);

class Device final : public ITrackedDeviceServerDriver {
    std::mutex lock;
    DriverPose_t pose{};
    VRInputComponentHandle_t clicks[4]{}, axes[4]{};
    TrackedDeviceIndex_t index = k_unTrackedDeviceIndexInvalid;
public:
    int slot = 0;
    EVRInitError Activate(uint32_t id) override {
        auto props = VRProperties()->TrackedDeviceToPropertyContainer(id);
        VRProperties()->SetStringProperty(props, Prop_ModelNumber_String,
            slot == 0 ? "Headset front marker" : slot == 1 ? "Joy-Con L" : "Joy-Con R");
        VRProperties()->SetStringProperty(props, Prop_RenderModelName_String,
            slot == 1 ? "oculus_quest_plus_controller_left" : "oculus_quest_plus_controller_right");
        if (slot) VRProperties()->SetInt32Property(props, Prop_ControllerRoleHint_Int32,
            slot == 1 ? TrackedControllerRole_LeftHand : TrackedControllerRole_RightHand);
        std::lock_guard<std::mutex> guard(lock);
        VRProperties()->SetStringProperty(props, Prop_ControllerType_String, "oculus_touch");
        VRProperties()->SetStringProperty(props, Prop_InputProfilePath_String, "{oculus}/input/touch_profile.json");
        const char* buttons[] = {slot == 1 ? "/input/x/click" : "/input/a/click",
            slot == 1 ? "/input/y/click" : "/input/b/click", "/input/joystick/click", "/input/system/click"};
        for (int i=0; i<4; ++i)
            VRDriverInput()->CreateBooleanComponent(props, buttons[i], &clicks[i]);
        const char* analog[] = {"/input/joystick/x", "/input/joystick/y", "/input/trigger/value", "/input/grip/value"};
        for (int i=0; i<4; ++i)
            VRDriverInput()->CreateScalarComponent(props, analog[i], &axes[i], VRScalarType_Absolute,
                i<2 ? VRScalarUnits_NormalizedTwoSided : VRScalarUnits_NormalizedOneSided);
        index = id;
        return VRInitError_None;
    }
    void Deactivate() override { std::lock_guard<std::mutex> guard(lock); index = k_unTrackedDeviceIndexInvalid; }
    void EnterStandby() override {}
    void* GetComponent(const char*) override { return nullptr; }
    void DebugRequest(const char*, char* out, uint32_t size) override { if (size) *out = 0; }
    DriverPose_t GetPose() override { std::lock_guard<std::mutex> guard(lock); return pose; }
    void update(const Sample& sample, const Controls& hand, bool connected) {
        DriverPose_t next{};
        next.qWorldFromDriverRotation.w = next.qDriverFromHeadRotation.w = next.qRotation.w = 1;
        next.deviceIsConnected = connected;
        double norm = 0;
        for (float q : sample.xyzw) norm += q*q;
        bool valid = connected && sample.valid == 1 && std::abs(norm-1) < .001;
        for (float x : sample.xyz) valid = valid && std::isfinite(x);
        next.poseIsValid = valid;
        next.result = valid ? TrackingResult_Running_OK : TrackingResult_Running_OutOfRange;
        if (valid) {
            for (int i=0; i<3; ++i) next.vecPosition[i] = sample.xyz[i];
            next.qRotation = {sample.xyzw[3], sample.xyzw[0], sample.xyzw[1], sample.xyzw[2]};
        }
        TrackedDeviceIndex_t id;
        { std::lock_guard<std::mutex> guard(lock); pose = next; id = index; }
        if (id == k_unTrackedDeviceIndexInvalid) return;
        unsigned bits = connected ? hand.buttons : 0;
        const unsigned masks[] = {1, 2, 4, 32};
        for (int i=0; i<4; ++i) VRDriverInput()->UpdateBooleanComponent(clicks[i], (bits & masks[i]) != 0, 0);
        float values[] = {hand.x, hand.y, float((bits >> 3) & 1), float((bits >> 4) & 1)};
        for (int i=0; i<4; ++i)
            VRDriverInput()->UpdateScalarComponent(axes[i], connected && std::isfinite(values[i]) ? values[i] : 0.f, 0);
        VRServerDriverHost()->TrackedDevicePoseUpdated(id, next, sizeof(next));
    }
};

class Provider final : public IServerTrackedDeviceProvider {
    SOCKET listener = INVALID_SOCKET;
    Device devices[3];
    Clock::time_point last{};
    bool receiving = false;
public:
    EVRInitError Init(IVRDriverContext* ctx) override {
        VR_INIT_SERVER_DRIVER_CONTEXT(ctx);
        WSADATA data{};
        if (WSAStartup(MAKEWORD(2,2), &data)) return VRInitError_Driver_Failed;
        listener = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(29761);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        u_long nonblocking = 1;
        if (bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) ||
            ioctlsocket(listener, FIONBIO, &nonblocking)) { Cleanup(); return VRInitError_Driver_Failed; }
        const char* serials[] = {"J6D-Head", "J6D-Left", "J6D-Right"};
        for (int i=1; i<3; ++i) {
            devices[i].slot = i;
            VRServerDriverHost()->TrackedDeviceAdded(serials[i],
                i ? TrackedDeviceClass_Controller : TrackedDeviceClass_GenericTracker, &devices[i]);
        }
        return VRInitError_None;
    }
    void RunFrame() override {
        Packet latest{};
        bool fresh = false;
        for (int n=0; n<64; ++n) {
            Packet incoming{};
            int bytes = recv(listener, reinterpret_cast<char*>(&incoming), sizeof(incoming), 0);
            if (bytes == SOCKET_ERROR) break;
            if (bytes == sizeof(incoming) && !memcmp(incoming.magic,"J6D2",4)) {
                latest = incoming;
                fresh = true;
            }
        }
        if (fresh) { last = Clock::now(); receiving = true; }
        else if (receiving && Clock::now()-last > std::chrono::milliseconds(250)) receiving = false;
        else return;
        for (int i=1; i<3; ++i) devices[i].update(latest.devices[i], latest.hands[i-1], fresh);
    }
    void Cleanup() override {
        if (listener != INVALID_SOCKET) closesocket(listener);
        listener = INVALID_SOCKET;
        receiving = false;
        WSACleanup();
        VR_CLEANUP_SERVER_DRIVER_CONTEXT();
    }
    const char* const* GetInterfaceVersions() override { return k_InterfaceVersions; }
    bool ShouldBlockStandbyMode() override { return false; }
    void EnterStandby() override {}
    void LeaveStandby() override {}
};
static Provider provider;
extern "C" __declspec(dllexport) void* HmdDriverFactory(const char* name, int* error) {
    if (!strcmp(name, IServerTrackedDeviceProvider_Version)) return &provider;
    if (error) *error = VRInitError_Init_InterfaceNotFound;
    return nullptr;
}
