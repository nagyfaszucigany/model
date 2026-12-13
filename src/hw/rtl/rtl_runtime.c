#include <HsFFI.h>
#include <stddef.h>

void jaide_rtl_runtime_init(void) {
    static char name[] = "jaide-rtl-sim";
    static char *arguments[] = {name, NULL};
    int argc = 1;
    char **argv = arguments;
    hs_init(&argc, &argv);
}

void jaide_rtl_runtime_exit(void) {
    hs_exit();
}
