#import <Foundation/Foundation.h>
#import <stdint.h>

NS_ASSUME_NONNULL_BEGIN

NSObject *_Nullable VDCreateVirtualDisplay(uint32_t width, uint32_t height, NSString *name);
uint32_t VDDisplayID(NSObject *display);
void VDDestroyVirtualDisplay(NSObject *display);

NS_ASSUME_NONNULL_END
