#import "VDPrivateBridge.h"
#import <CoreGraphics/CoreGraphics.h>
#import <objc/message.h>

static BOOL VDSetValue(NSObject *object, NSString *key, id value) {
    @try {
        [object setValue:value forKey:key];
        return YES;
    } @catch (NSException *exception) {
        fprintf(stderr, "warning: failed to set descriptor key '%s': %s\n",
                key.UTF8String, exception.reason.UTF8String ?: "unknown exception");
        return NO;
    }
}

static id VDCreateMode(uint32_t width, uint32_t height) {
    Class modeClass = NSClassFromString(@"CGVirtualDisplayMode");
    if (!modeClass) {
        fprintf(stderr, "error: CGVirtualDisplayMode class was not found.\n");
        return nil;
    }

    SEL selector = NSSelectorFromString(@"initWithWidth:height:refreshRate:");
    if (![modeClass instancesRespondToSelector:selector]) {
        fprintf(stderr, "error: CGVirtualDisplayMode does not respond to initWithWidth:height:refreshRate:.\n");
        return nil;
    }

    id allocated = [modeClass alloc];
    id mode = ((id (*)(id, SEL, NSUInteger, NSUInteger, double))objc_msgSend)(allocated, selector, (NSUInteger)width, (NSUInteger)height, 60.0);
    fprintf(stderr, "diagnostic: created CGVirtualDisplayMode request=%ux%u object=%s\n",
            width, height, [[mode description] UTF8String] ?: "(nil)");
    return mode;
}

static BOOL VDApplySettings(id display, uint32_t width, uint32_t height) {
    Class settingsClass = NSClassFromString(@"CGVirtualDisplaySettings");
    if (!settingsClass) {
        fprintf(stderr, "error: CGVirtualDisplaySettings class was not found.\n");
        return NO;
    }

    NSObject *settings = [[settingsClass alloc] init];
    VDSetValue(settings, @"hiDPI", @NO);
    VDSetValue(settings, @"rotation", @0);

    id mode = VDCreateMode(width, height);
    if (!mode) {
        return NO;
    }
    VDSetValue(settings, @"modes", @[mode]);

    SEL selector = NSSelectorFromString(@"applySettings:");
    if (![display respondsToSelector:selector]) {
        fprintf(stderr, "error: CGVirtualDisplay does not respond to applySettings:.\n");
        return NO;
    }

    BOOL applied = ((BOOL (*)(id, SEL, id))objc_msgSend)(display, selector, settings);
    fprintf(stderr, "diagnostic: applySettings returned %s for requested mode %ux%u\n",
            applied ? "YES" : "NO", width, height);
    return applied;
}

NSObject *_Nullable VDCreateVirtualDisplay(uint32_t width, uint32_t height, NSString *name) {
    Class descClass = NSClassFromString(@"CGVirtualDisplayDescriptor");
    if (!descClass) {
        fprintf(stderr, "error: CGVirtualDisplayDescriptor class was not found. This private API may be unavailable on this macOS build.\n");
        return nil;
    }

    Class displayClass = NSClassFromString(@"CGVirtualDisplay");
    if (!displayClass) {
        fprintf(stderr, "error: CGVirtualDisplay class was not found. This private API may be unavailable on this macOS build.\n");
        return nil;
    }

    NSObject *desc = [[descClass alloc] init];
    VDSetValue(desc, @"name", name);
    VDSetValue(desc, @"vendorID", @505);
    VDSetValue(desc, @"productID", @1);
    VDSetValue(desc, @"serialNum", @1);
    VDSetValue(desc, @"serialNumber", @1);
    VDSetValue(desc, @"maxPixelsWide", @(width));
    VDSetValue(desc, @"maxPixelsHigh", @(height));
    VDSetValue(desc, @"sizeInMillimeters", [NSValue valueWithSize:NSMakeSize(600, 340)]);
    VDSetValue(desc, @"queue", dispatch_get_main_queue());
    VDSetValue(desc, @"whitePoint", [NSValue valueWithPoint:NSMakePoint(0.3125, 0.3291)]);
    VDSetValue(desc, @"bluePrimary", [NSValue valueWithPoint:NSMakePoint(0.1494, 0.0557)]);
    VDSetValue(desc, @"greenPrimary", [NSValue valueWithPoint:NSMakePoint(0.2559, 0.6983)]);
    VDSetValue(desc, @"redPrimary", [NSValue valueWithPoint:NSMakePoint(0.6797, 0.3203)]);
    VDSetValue(desc, @"terminationHandler", nil);

    SEL initSelector = NSSelectorFromString(@"initWithDescriptor:");
    if (![displayClass instancesRespondToSelector:initSelector]) {
        fprintf(stderr, "error: CGVirtualDisplay does not respond to initWithDescriptor:. Private API shape changed.\n");
        return nil;
    }

    id allocated = [displayClass alloc];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
    id display = [allocated performSelector:initSelector withObject:desc];
#pragma clang diagnostic pop

    if (!display) {
        fprintf(stderr, "error: initWithDescriptor: returned nil.\n");
        return nil;
    }

    if (![display isKindOfClass:[NSObject class]]) {
        fprintf(stderr, "error: initWithDescriptor: did not return an NSObject.\n");
        return nil;
    }

    if (!VDApplySettings(display, width, height)) {
        fprintf(stderr, "error: applySettings: failed.\n");
        return nil;
    }

    return display;
}

uint32_t VDDisplayID(NSObject *display) {
    @try {
        id value = [display valueForKey:@"displayID"];
        if ([value respondsToSelector:@selector(unsignedIntValue)]) {
            return [value unsignedIntValue];
        }
        fprintf(stderr, "warning: displayID had unexpected Objective-C type.\n");
    } @catch (NSException *exception) {
        fprintf(stderr, "warning: failed to read displayID via KVC: %s\n",
                exception.reason.UTF8String ?: "unknown exception");
    }
    return 0;
}

void VDDestroyVirtualDisplay(NSObject *display) {
    NSArray<NSString *> *selectors = @[@"invalidate", @"destroy", @"releaseDisplay"];
    for (NSString *name in selectors) {
        SEL selector = NSSelectorFromString(name);
        if ([display respondsToSelector:selector]) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
            [display performSelector:selector];
#pragma clang diagnostic pop
            return;
        }
    }
}
