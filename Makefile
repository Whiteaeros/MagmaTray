CC ?= gcc
CFLAGS ?= -O3 -Wall -Wextra
LDFLAGS ?= -lm -ldl

BIN_3D := applet/magmatray_cfd3d
BIN_2D := applet/magmatray_cfd

.PHONY: all clean

all: $(BIN_3D) $(BIN_2D)

$(BIN_3D): applet/src/magmatray_cfd3d.c
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_2D): applet/src/magmatray_cfd.c
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(BIN_3D) $(BIN_2D)
