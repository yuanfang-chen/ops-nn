#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <fcntl.h>
#include <cstring>
#include <map>
#include <regex>


#include "acl/acl.h"
#include "aclnn_sigmoid_cross_entropy_with_logits_grad_v2.h"

#define SUCCESS 0
#define FAILED 1

#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define WARN_LOG(fmt, args...) fprintf(stdout, "[WARN]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stderr, "[ERROR]  " fmt "\n", ##args)

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)



// --- Utility functions for file I/O and tensor creation ---

bool ReadFile(const std::string &filePath, size_t &fileSize, void *buffer, size_t bufferSize)
{
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        ERROR_LOG("Failed to open file: %s", filePath.c_str());
        return false;
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    fileSize = static_cast<size_t>(size);

    if (fileSize > bufferSize) {
        ERROR_LOG("File size (%zu) is larger than buffer size (%zu). If the use case file has been modified, please add '--build' in your command", fileSize, bufferSize);
        file.close();
        return false;
    }

    if (!file.read(static_cast<char *>(buffer), size)) {
        ERROR_LOG("Failed to read the entire file: %s", filePath.c_str());
        file.close();
        return false;
    }

    file.close();
    return true;
}


bool WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    if (buffer == nullptr) {
        ERROR_LOG("Write file failed, buffer is nullptr.");
        return false;
    }

    size_t lastSlash = filePath.find_last_of('/');
    if (lastSlash != std::string::npos) {
        std::string dirPath = filePath.substr(0, lastSlash);
        std::string cmd = "mkdir -p " + dirPath;
        int ret = system(cmd.c_str());
        if (ret != 0) {
            ERROR_LOG("Failed to create directory: %s", dirPath.c_str());
            return false;
        }
    }

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWRITE);
    if (fd < 0) {
        ERROR_LOG("Failed to open file: %s", filePath.c_str());
        return false;
    }

    const char *data = static_cast<const char *>(buffer);
    size_t bytesWritten = 0;
    const size_t chunkSize = 1024 * 1024 * 1024; // 1GB chunk size

    while (bytesWritten < size) {
        size_t bytesToWrite = std::min(chunkSize, size - bytesWritten);
        ssize_t writeResult = write(fd, data + bytesWritten, bytesToWrite);

        if (writeResult < 0) {
            ERROR_LOG("Write file failed with error.");
            close(fd);
            return false;
        }
        
        bytesWritten += static_cast<size_t>(writeResult);

        if (static_cast<size_t>(writeResult) != bytesToWrite) {
            ERROR_LOG("Partial write occurred. Wrote %zu of %zu bytes.", static_cast<size_t>(writeResult), bytesToWrite);
            break;
        }
    }

    close(fd);

    if (bytesWritten != size) {
        ERROR_LOG("Write file size mismatch. Expected %zu, but wrote %zu.", size, bytesWritten);
        return false;
    }

    return true;
}

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

int Init(int32_t deviceId, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return FAILED);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return FAILED);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return FAILED);
    return SUCCESS;
}

template <typename T>
int CreateInputTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr, aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return FAILED);
    
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return FAILED);
    
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return FAILED);
    return SUCCESS;
}

int CreateOutputTensor(const std::vector<int64_t> &shape, size_t type_size, void **deviceAddr, aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * type_size;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return FAILED);
    
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return FAILED);
    return SUCCESS;
}

// --- Helper: Parse Python-style shape dict string: {'name': [(d1, d2)], ...} ---
std::map<std::string, std::vector<int64_t>> ParseOutputShapesStr(const std::string& input) {
    std::map<std::string, std::vector<int64_t>> shapeMap;
    if (input.empty()) return shapeMap;

    // Regex to match: 'name': [(dim1, dim2, ...)]
    std::regex re(R"('(\w+)':\s*\[\(([\d,\s]+)\)\])");
    std::sregex_iterator next(input.begin(), input.end(), re);
    std::sregex_iterator end;

    while (next != end) {
        std::smatch match = *next;
        std::string name = match[1].str();
        std::string dims_str = match[2].str();

        std::vector<int64_t> dims;
        std::regex num_re(R"(\d+)");
        std::sregex_iterator num_next(dims_str.begin(), dims_str.end(), num_re);
        std::sregex_iterator num_end;

        while (num_next != num_end) {
            dims.push_back(std::stoll(num_next->str()));
            num_next++;
        }
        shapeMap[name] = dims;
        next++;
    }
    return shapeMap;
}


int run_case_SigmoidCEGradV2_1d_no_weight(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::string reduction = "none";

    // Scalar Inputs

    // Tensor Pointers
    void* doutDeviceAddr = nullptr;
    aclTensor* doutTensor = nullptr;
    void* gradientDeviceAddr = nullptr;
    aclTensor* gradientTensor = nullptr;
    void* pos_weightDeviceAddr = nullptr;
    aclTensor* pos_weightTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* targetDeviceAddr = nullptr;
    aclTensor* targetTensor = nullptr;
    void* weightDeviceAddr = nullptr;
    aclTensor* weightTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/czw2/ops-math/experimental/math/sigmoid_cross_entropy_with_logits_grad_v2/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/sigmoidcrossentropywithlogitsgradv2_sigmoidcegradv2_1d_no_weight_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {128};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<float> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(float));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'target'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/target.bin";
        std::vector<int64_t> targetShape = {128};
        if (outputShapes.count("target") > 0) {
            targetShape = outputShapes.at("target");
            INFO_LOG("Output Shape Override applied for input target");
        }
        size_t targetSize = GetShapeSize(targetShape);
        std::vector<float> targetHostData(targetSize);
        size_t targetFileSize = 0;
        ReadFile(finalDataPath, targetFileSize, targetHostData.data(), targetSize * sizeof(float));
        ret = CreateInputTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_FLOAT, &targetTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'dout'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dout.bin";
        std::vector<int64_t> doutShape = {128};
        if (outputShapes.count("dout") > 0) {
            doutShape = outputShapes.at("dout");
            INFO_LOG("Output Shape Override applied for input dout");
        }
        size_t doutSize = GetShapeSize(doutShape);
        std::vector<float> doutHostData(doutSize);
        size_t doutFileSize = 0;
        ReadFile(finalDataPath, doutFileSize, doutHostData.data(), doutSize * sizeof(float));
        ret = CreateInputTensor(doutHostData, doutShape, &doutDeviceAddr, aclDataType::ACL_FLOAT, &doutTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    // Optional input 'weight' not provided, remains nullptr.
    // Optional input 'pos_weight' not provided, remains nullptr.
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'gradient'
        std::vector<int64_t> gradientShape = {128};
        if (outputShapes.count("gradient") > 0) {
            gradientShape = outputShapes.at("gradient");
            INFO_LOG("Output Shape Override applied for output gradient");
        }
        ret = CreateOutputTensor(gradientShape, sizeof(float), &gradientDeviceAddr, aclDataType::ACL_FLOAT, &gradientTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSigmoidCrossEntropyWithLogitsGradV2GetWorkspaceSize(predictTensor, targetTensor, doutTensor, nullptr, nullptr, const_cast<char*>(reduction.c_str()), gradientTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSigmoidCrossEntropyWithLogitsGradV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'gradient'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/gradient.bin";
        std::vector<int64_t> gradientShape = {128};
        if (outputShapes.count("gradient") > 0) { gradientShape = outputShapes.at("gradient"); }
        size_t gradientSize = GetShapeSize(gradientShape);
        std::vector<float> gradientResultData(gradientSize);
        ret = aclrtMemcpy(gradientResultData.data(), gradientSize * sizeof(float), gradientDeviceAddr, gradientSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, gradientResultData.data(), gradientSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (doutTensor) aclDestroyTensor(doutTensor);
    if (doutDeviceAddr) aclrtFree(doutDeviceAddr);
    if (gradientTensor) aclDestroyTensor(gradientTensor);
    if (gradientDeviceAddr) aclrtFree(gradientDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (targetTensor) aclDestroyTensor(targetTensor);
    if (targetDeviceAddr) aclrtFree(targetDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_SigmoidCEGradV2_2d_weight_pos_scalar(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::string reduction = "mean";

    // Scalar Inputs

    // Tensor Pointers
    void* doutDeviceAddr = nullptr;
    aclTensor* doutTensor = nullptr;
    void* gradientDeviceAddr = nullptr;
    aclTensor* gradientTensor = nullptr;
    void* pos_weightDeviceAddr = nullptr;
    aclTensor* pos_weightTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* targetDeviceAddr = nullptr;
    aclTensor* targetTensor = nullptr;
    void* weightDeviceAddr = nullptr;
    aclTensor* weightTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/czw2/ops-math/experimental/math/sigmoid_cross_entropy_with_logits_grad_v2/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/sigmoidcrossentropywithlogitsgradv2_sigmoidcegradv2_2d_weight_pos_scalar_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {64, 64};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<float> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(float));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'target'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/target.bin";
        std::vector<int64_t> targetShape = {64, 64};
        if (outputShapes.count("target") > 0) {
            targetShape = outputShapes.at("target");
            INFO_LOG("Output Shape Override applied for input target");
        }
        size_t targetSize = GetShapeSize(targetShape);
        std::vector<float> targetHostData(targetSize);
        size_t targetFileSize = 0;
        ReadFile(finalDataPath, targetFileSize, targetHostData.data(), targetSize * sizeof(float));
        ret = CreateInputTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_FLOAT, &targetTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'dout'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dout.bin";
        std::vector<int64_t> doutShape = {64, 64};
        if (outputShapes.count("dout") > 0) {
            doutShape = outputShapes.at("dout");
            INFO_LOG("Output Shape Override applied for input dout");
        }
        size_t doutSize = GetShapeSize(doutShape);
        std::vector<float> doutHostData(doutSize);
        size_t doutFileSize = 0;
        ReadFile(finalDataPath, doutFileSize, doutHostData.data(), doutSize * sizeof(float));
        ret = CreateInputTensor(doutHostData, doutShape, &doutDeviceAddr, aclDataType::ACL_FLOAT, &doutTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'weight'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/weight.bin";
        std::vector<int64_t> weightShape = {64};
        if (outputShapes.count("weight") > 0) {
            weightShape = outputShapes.at("weight");
            INFO_LOG("Output Shape Override applied for input weight");
        }
        size_t weightSize = GetShapeSize(weightShape);
        std::vector<float> weightHostData(weightSize);
        size_t weightFileSize = 0;
        ReadFile(finalDataPath, weightFileSize, weightHostData.data(), weightSize * sizeof(float));
        ret = CreateInputTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weightTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'pos_weight'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/pos_weight.bin";
        std::vector<int64_t> pos_weightShape = {1};
        if (outputShapes.count("pos_weight") > 0) {
            pos_weightShape = outputShapes.at("pos_weight");
            INFO_LOG("Output Shape Override applied for input pos_weight");
        }
        size_t pos_weightSize = GetShapeSize(pos_weightShape);
        std::vector<float> pos_weightHostData(pos_weightSize);
        size_t pos_weightFileSize = 0;
        ReadFile(finalDataPath, pos_weightFileSize, pos_weightHostData.data(), pos_weightSize * sizeof(float));
        ret = CreateInputTensor(pos_weightHostData, pos_weightShape, &pos_weightDeviceAddr, aclDataType::ACL_FLOAT, &pos_weightTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'gradient'
        std::vector<int64_t> gradientShape = {64, 64};
        if (outputShapes.count("gradient") > 0) {
            gradientShape = outputShapes.at("gradient");
            INFO_LOG("Output Shape Override applied for output gradient");
        }
        ret = CreateOutputTensor(gradientShape, sizeof(float), &gradientDeviceAddr, aclDataType::ACL_FLOAT, &gradientTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSigmoidCrossEntropyWithLogitsGradV2GetWorkspaceSize(predictTensor, targetTensor, doutTensor, weightTensor, pos_weightTensor, const_cast<char*>(reduction.c_str()), gradientTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSigmoidCrossEntropyWithLogitsGradV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'gradient'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/gradient.bin";
        std::vector<int64_t> gradientShape = {64, 64};
        if (outputShapes.count("gradient") > 0) { gradientShape = outputShapes.at("gradient"); }
        size_t gradientSize = GetShapeSize(gradientShape);
        std::vector<float> gradientResultData(gradientSize);
        ret = aclrtMemcpy(gradientResultData.data(), gradientSize * sizeof(float), gradientDeviceAddr, gradientSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, gradientResultData.data(), gradientSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (doutTensor) aclDestroyTensor(doutTensor);
    if (doutDeviceAddr) aclrtFree(doutDeviceAddr);
    if (gradientTensor) aclDestroyTensor(gradientTensor);
    if (gradientDeviceAddr) aclrtFree(gradientDeviceAddr);
    if (pos_weightTensor) aclDestroyTensor(pos_weightTensor);
    if (pos_weightDeviceAddr) aclrtFree(pos_weightDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (targetTensor) aclDestroyTensor(targetTensor);
    if (targetDeviceAddr) aclrtFree(targetDeviceAddr);
    if (weightTensor) aclDestroyTensor(weightTensor);
    if (weightDeviceAddr) aclrtFree(weightDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_SigmoidCEGradV2_2d_weight_pos_scalar_f16(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::string reduction = "mean";

    // Scalar Inputs

    // Tensor Pointers
    void* doutDeviceAddr = nullptr;
    aclTensor* doutTensor = nullptr;
    void* gradientDeviceAddr = nullptr;
    aclTensor* gradientTensor = nullptr;
    void* pos_weightDeviceAddr = nullptr;
    aclTensor* pos_weightTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* targetDeviceAddr = nullptr;
    aclTensor* targetTensor = nullptr;
    void* weightDeviceAddr = nullptr;
    aclTensor* weightTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/czw2/ops-math/experimental/math/sigmoid_cross_entropy_with_logits_grad_v2/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/sigmoidcrossentropywithlogitsgradv2_sigmoidcegradv2_2d_weight_pos_scalar_f16_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {64, 64};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<aclFloat16> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(uint16_t));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT16, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'target'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/target.bin";
        std::vector<int64_t> targetShape = {64, 64};
        if (outputShapes.count("target") > 0) {
            targetShape = outputShapes.at("target");
            INFO_LOG("Output Shape Override applied for input target");
        }
        size_t targetSize = GetShapeSize(targetShape);
        std::vector<aclFloat16> targetHostData(targetSize);
        size_t targetFileSize = 0;
        ReadFile(finalDataPath, targetFileSize, targetHostData.data(), targetSize * sizeof(uint16_t));
        ret = CreateInputTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_FLOAT16, &targetTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'dout'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dout.bin";
        std::vector<int64_t> doutShape = {64, 64};
        if (outputShapes.count("dout") > 0) {
            doutShape = outputShapes.at("dout");
            INFO_LOG("Output Shape Override applied for input dout");
        }
        size_t doutSize = GetShapeSize(doutShape);
        std::vector<aclFloat16> doutHostData(doutSize);
        size_t doutFileSize = 0;
        ReadFile(finalDataPath, doutFileSize, doutHostData.data(), doutSize * sizeof(uint16_t));
        ret = CreateInputTensor(doutHostData, doutShape, &doutDeviceAddr, aclDataType::ACL_FLOAT16, &doutTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'weight'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/weight.bin";
        std::vector<int64_t> weightShape = {64};
        if (outputShapes.count("weight") > 0) {
            weightShape = outputShapes.at("weight");
            INFO_LOG("Output Shape Override applied for input weight");
        }
        size_t weightSize = GetShapeSize(weightShape);
        std::vector<aclFloat16> weightHostData(weightSize);
        size_t weightFileSize = 0;
        ReadFile(finalDataPath, weightFileSize, weightHostData.data(), weightSize * sizeof(uint16_t));
        ret = CreateInputTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT16, &weightTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'pos_weight'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/pos_weight.bin";
        std::vector<int64_t> pos_weightShape = {1};
        if (outputShapes.count("pos_weight") > 0) {
            pos_weightShape = outputShapes.at("pos_weight");
            INFO_LOG("Output Shape Override applied for input pos_weight");
        }
        size_t pos_weightSize = GetShapeSize(pos_weightShape);
        std::vector<aclFloat16> pos_weightHostData(pos_weightSize);
        size_t pos_weightFileSize = 0;
        ReadFile(finalDataPath, pos_weightFileSize, pos_weightHostData.data(), pos_weightSize * sizeof(uint16_t));
        ret = CreateInputTensor(pos_weightHostData, pos_weightShape, &pos_weightDeviceAddr, aclDataType::ACL_FLOAT16, &pos_weightTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'gradient'
        std::vector<int64_t> gradientShape = {64, 64};
        if (outputShapes.count("gradient") > 0) {
            gradientShape = outputShapes.at("gradient");
            INFO_LOG("Output Shape Override applied for output gradient");
        }
        ret = CreateOutputTensor(gradientShape, sizeof(uint16_t), &gradientDeviceAddr, aclDataType::ACL_FLOAT16, &gradientTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSigmoidCrossEntropyWithLogitsGradV2GetWorkspaceSize(predictTensor, targetTensor, doutTensor, weightTensor, pos_weightTensor, const_cast<char*>(reduction.c_str()), gradientTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSigmoidCrossEntropyWithLogitsGradV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'gradient'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/gradient.bin";
        std::vector<int64_t> gradientShape = {64, 64};
        if (outputShapes.count("gradient") > 0) { gradientShape = outputShapes.at("gradient"); }
        size_t gradientSize = GetShapeSize(gradientShape);
        std::vector<aclFloat16> gradientResultData(gradientSize);
        ret = aclrtMemcpy(gradientResultData.data(), gradientSize * sizeof(uint16_t), gradientDeviceAddr, gradientSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, gradientResultData.data(), gradientSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (doutTensor) aclDestroyTensor(doutTensor);
    if (doutDeviceAddr) aclrtFree(doutDeviceAddr);
    if (gradientTensor) aclDestroyTensor(gradientTensor);
    if (gradientDeviceAddr) aclrtFree(gradientDeviceAddr);
    if (pos_weightTensor) aclDestroyTensor(pos_weightTensor);
    if (pos_weightDeviceAddr) aclrtFree(pos_weightDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (targetTensor) aclDestroyTensor(targetTensor);
    if (targetDeviceAddr) aclrtFree(targetDeviceAddr);
    if (weightTensor) aclDestroyTensor(weightTensor);
    if (weightDeviceAddr) aclrtFree(weightDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_SigmoidCEGradV2_2d_weight_pos_scalar_bf16(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    std::string reduction = "mean";

    // Scalar Inputs

    // Tensor Pointers
    void* doutDeviceAddr = nullptr;
    aclTensor* doutTensor = nullptr;
    void* gradientDeviceAddr = nullptr;
    aclTensor* gradientTensor = nullptr;
    void* pos_weightDeviceAddr = nullptr;
    aclTensor* pos_weightTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* targetDeviceAddr = nullptr;
    aclTensor* targetTensor = nullptr;
    void* weightDeviceAddr = nullptr;
    aclTensor* weightTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/czw2/ops-math/experimental/math/sigmoid_cross_entropy_with_logits_grad_v2/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/sigmoidcrossentropywithlogitsgradv2_sigmoidcegradv2_2d_weight_pos_scalar_bf16_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {64, 64};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<int16_t> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(uint16_t));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_BF16, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'target'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/target.bin";
        std::vector<int64_t> targetShape = {64, 64};
        if (outputShapes.count("target") > 0) {
            targetShape = outputShapes.at("target");
            INFO_LOG("Output Shape Override applied for input target");
        }
        size_t targetSize = GetShapeSize(targetShape);
        std::vector<int16_t> targetHostData(targetSize);
        size_t targetFileSize = 0;
        ReadFile(finalDataPath, targetFileSize, targetHostData.data(), targetSize * sizeof(uint16_t));
        ret = CreateInputTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_BF16, &targetTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'dout'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dout.bin";
        std::vector<int64_t> doutShape = {64, 64};
        if (outputShapes.count("dout") > 0) {
            doutShape = outputShapes.at("dout");
            INFO_LOG("Output Shape Override applied for input dout");
        }
        size_t doutSize = GetShapeSize(doutShape);
        std::vector<int16_t> doutHostData(doutSize);
        size_t doutFileSize = 0;
        ReadFile(finalDataPath, doutFileSize, doutHostData.data(), doutSize * sizeof(uint16_t));
        ret = CreateInputTensor(doutHostData, doutShape, &doutDeviceAddr, aclDataType::ACL_BF16, &doutTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'weight'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/weight.bin";
        std::vector<int64_t> weightShape = {64};
        if (outputShapes.count("weight") > 0) {
            weightShape = outputShapes.at("weight");
            INFO_LOG("Output Shape Override applied for input weight");
        }
        size_t weightSize = GetShapeSize(weightShape);
        std::vector<int16_t> weightHostData(weightSize);
        size_t weightFileSize = 0;
        ReadFile(finalDataPath, weightFileSize, weightHostData.data(), weightSize * sizeof(uint16_t));
        ret = CreateInputTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_BF16, &weightTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'pos_weight'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/pos_weight.bin";
        std::vector<int64_t> pos_weightShape = {1};
        if (outputShapes.count("pos_weight") > 0) {
            pos_weightShape = outputShapes.at("pos_weight");
            INFO_LOG("Output Shape Override applied for input pos_weight");
        }
        size_t pos_weightSize = GetShapeSize(pos_weightShape);
        std::vector<int16_t> pos_weightHostData(pos_weightSize);
        size_t pos_weightFileSize = 0;
        ReadFile(finalDataPath, pos_weightFileSize, pos_weightHostData.data(), pos_weightSize * sizeof(uint16_t));
        ret = CreateInputTensor(pos_weightHostData, pos_weightShape, &pos_weightDeviceAddr, aclDataType::ACL_BF16, &pos_weightTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'gradient'
        std::vector<int64_t> gradientShape = {64, 64};
        if (outputShapes.count("gradient") > 0) {
            gradientShape = outputShapes.at("gradient");
            INFO_LOG("Output Shape Override applied for output gradient");
        }
        ret = CreateOutputTensor(gradientShape, sizeof(uint16_t), &gradientDeviceAddr, aclDataType::ACL_BF16, &gradientTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSigmoidCrossEntropyWithLogitsGradV2GetWorkspaceSize(predictTensor, targetTensor, doutTensor, weightTensor, pos_weightTensor, const_cast<char*>(reduction.c_str()), gradientTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSigmoidCrossEntropyWithLogitsGradV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'gradient'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/gradient.bin";
        std::vector<int64_t> gradientShape = {64, 64};
        if (outputShapes.count("gradient") > 0) { gradientShape = outputShapes.at("gradient"); }
        size_t gradientSize = GetShapeSize(gradientShape);
        std::vector<int16_t> gradientResultData(gradientSize);
        ret = aclrtMemcpy(gradientResultData.data(), gradientSize * sizeof(uint16_t), gradientDeviceAddr, gradientSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, gradientResultData.data(), gradientSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (doutTensor) aclDestroyTensor(doutTensor);
    if (doutDeviceAddr) aclrtFree(doutDeviceAddr);
    if (gradientTensor) aclDestroyTensor(gradientTensor);
    if (gradientDeviceAddr) aclrtFree(gradientDeviceAddr);
    if (pos_weightTensor) aclDestroyTensor(pos_weightTensor);
    if (pos_weightDeviceAddr) aclrtFree(pos_weightDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (targetTensor) aclDestroyTensor(targetTensor);
    if (targetDeviceAddr) aclrtFree(targetDeviceAddr);
    if (weightTensor) aclDestroyTensor(weightTensor);
    if (weightDeviceAddr) aclrtFree(weightDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    std::string case_name;
    std::string timestamp;
    std::string output_shapes_str;

    // Robust argument parsing
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--case_name") == 0 && i + 1 < argc) {
            case_name = argv[++i];
        } else if (strcmp(argv[i], "--timestamp") == 0 && i + 1 < argc) {
            timestamp = argv[++i];
        } else if (strcmp(argv[i], "--output_shapes") == 0 && i + 1 < argc) {
            output_shapes_str = argv[++i];
        }
    }

    if (case_name.empty() || timestamp.empty()) {
        std::cout << "Usage: " << argv[0] << " --case_name <case> --timestamp <ts> [--output_shapes <dict_str>]" << std::endl;
        return FAILED;
    }

    // Parse Output Shapes
    auto outputShapes = ParseOutputShapesStr(output_shapes_str);
    auto ret = FAILED;

    if (case_name == "SigmoidCEGradV2_1d_no_weight") {
        INFO_LOG("Running case: SigmoidCEGradV2_1d_no_weight");
        ret = run_case_SigmoidCEGradV2_1d_no_weight(timestamp, outputShapes);
    }
    else if (case_name == "SigmoidCEGradV2_2d_weight_pos_scalar") {
        INFO_LOG("Running case: SigmoidCEGradV2_2d_weight_pos_scalar");
        ret = run_case_SigmoidCEGradV2_2d_weight_pos_scalar(timestamp, outputShapes);
    }
    else if (case_name == "SigmoidCEGradV2_2d_weight_pos_scalar_f16") {
        INFO_LOG("Running case: SigmoidCEGradV2_2d_weight_pos_scalar_f16");
        ret = run_case_SigmoidCEGradV2_2d_weight_pos_scalar_f16(timestamp, outputShapes);
    }
    else if (case_name == "SigmoidCEGradV2_2d_weight_pos_scalar_bf16") {
        INFO_LOG("Running case: SigmoidCEGradV2_2d_weight_pos_scalar_bf16");
        ret = run_case_SigmoidCEGradV2_2d_weight_pos_scalar_bf16(timestamp, outputShapes);
    }
    else {
        ERROR_LOG("Unknown case name: %s", case_name.c_str());
    }

    // 3. PRINT FINAL STATUS
    if (ret == SUCCESS) {
        INFO_LOG("Successfully generated output for '%s' !", case_name.c_str());
    } else {
        ERROR_LOG("Failed to generate output for '%s' !", case_name.c_str());
    }
    return ret;
}