#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <stdint.h>

extern "C" {

void* ane_load_model(const char* mlmodelc_path) {
    @autoreleasepool {
        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mlmodelc_path]];
        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        MLModel *model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if (!model || err) {
            return nullptr;
        }
        return (__bridge_retained void*)model;
    }
}

void ane_free_model(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        MLModel *model = (__bridge_transfer MLModel*)handle;
        (void)model;
    }
}

int ane_matmul_fp16(void* handle, void* a_ptr, void* b_ptr, void* out_ptr, int M, int K, int N) {
    @autoreleasepool {
        MLModel *model = (__bridge MLModel*)handle;
        NSError *err = nil;
        MLMultiArray *a = [[MLMultiArray alloc]
            initWithDataPointer:a_ptr
                          shape:@[@1, @(M), @(K)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(M * K), @(K), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -1;
        MLMultiArray *b = [[MLMultiArray alloc]
            initWithDataPointer:b_ptr
                          shape:@[@1, @(N), @(K)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(N * K), @(K), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -2;
        MLMultiArray *out = [[MLMultiArray alloc]
            initWithDataPointer:out_ptr
                          shape:@[@1, @(M), @(N)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(M * N), @(N), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -3;
        MLDictionaryFeatureProvider *prov = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"a": a, @"b": b} error:&err];
        if (err) return -4;
        MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
        opts.outputBackings = @{@"out": out};
        id<MLFeatureProvider> res = [model predictionFromFeatures:prov options:opts error:&err];
        if (!res || err) return -5;
        return 0;
    }
}

int ane_mlp_fp16(
    void* handle,
    void* x_ptr,
    void* wg_ptr,
    void* wu_ptr,
    void* wd_ptr,
    void* out_ptr,
    int M,
    int H,
    int I
) {
    @autoreleasepool {
        MLModel *model = (__bridge MLModel*)handle;
        NSError *err = nil;
        MLMultiArray *x = [[MLMultiArray alloc]
            initWithDataPointer:x_ptr
                          shape:@[@1, @(M), @(H)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(M * H), @(H), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -1;
        MLMultiArray *wg = [[MLMultiArray alloc]
            initWithDataPointer:wg_ptr
                          shape:@[@1, @(I), @(H)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(I * H), @(H), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -2;
        MLMultiArray *wu = [[MLMultiArray alloc]
            initWithDataPointer:wu_ptr
                          shape:@[@1, @(I), @(H)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(I * H), @(H), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -3;
        MLMultiArray *wd = [[MLMultiArray alloc]
            initWithDataPointer:wd_ptr
                          shape:@[@1, @(H), @(I)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(H * I), @(I), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -4;
        MLMultiArray *out = [[MLMultiArray alloc]
            initWithDataPointer:out_ptr
                          shape:@[@1, @(M), @(H)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(M * H), @(H), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -5;
        MLDictionaryFeatureProvider *prov = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"x": x, @"wg": wg, @"wu": wu, @"wd": wd} error:&err];
        if (err) return -6;
        MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
        opts.outputBackings = @{@"out": out};
        id<MLFeatureProvider> res = [model predictionFromFeatures:prov options:opts error:&err];
        if (!res || err) return -7;
        return 0;
    }
}

int ane_sdpa_fp16(
    void* handle,
    void* q_ptr,
    void* k_ptr,
    void* v_ptr,
    void* mask_ptr,
    void* out_ptr,
    int n_q,
    int n_kv,
    int q_len,
    int kv_len,
    int head_dim
) {
    @autoreleasepool {
        MLModel *model = (__bridge MLModel*)handle;
        NSError *err = nil;
        MLMultiArray *q = [[MLMultiArray alloc]
            initWithDataPointer:q_ptr
                          shape:@[@1, @(n_q), @(q_len), @(head_dim)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(n_q * q_len * head_dim), @(q_len * head_dim), @(head_dim), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -1;
        MLMultiArray *k = [[MLMultiArray alloc]
            initWithDataPointer:k_ptr
                          shape:@[@1, @(n_kv), @(kv_len), @(head_dim)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(n_kv * kv_len * head_dim), @(kv_len * head_dim), @(head_dim), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -2;
        MLMultiArray *v = [[MLMultiArray alloc]
            initWithDataPointer:v_ptr
                          shape:@[@1, @(n_kv), @(kv_len), @(head_dim)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(n_kv * kv_len * head_dim), @(kv_len * head_dim), @(head_dim), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -3;
        MLMultiArray *mask = [[MLMultiArray alloc]
            initWithDataPointer:mask_ptr
                          shape:@[@1, @1, @(q_len), @(kv_len)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(q_len * kv_len), @(q_len * kv_len), @(kv_len), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -4;
        MLMultiArray *out = [[MLMultiArray alloc]
            initWithDataPointer:out_ptr
                          shape:@[@1, @(n_q), @(q_len), @(head_dim)]
                       dataType:MLMultiArrayDataTypeFloat16
                        strides:@[@(n_q * q_len * head_dim), @(q_len * head_dim), @(head_dim), @1]
                    deallocator:nil
                          error:&err];
        if (err) return -5;
        MLDictionaryFeatureProvider *prov = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"q": q, @"k": k, @"v": v, @"mask": mask} error:&err];
        if (err) return -6;
        MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
        opts.outputBackings = @{@"out": out};
        id<MLFeatureProvider> res = [model predictionFromFeatures:prov options:opts error:&err];
        if (!res || err) return -7;
        return 0;
    }
}

}
