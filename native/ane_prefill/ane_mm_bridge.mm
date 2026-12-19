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

}
