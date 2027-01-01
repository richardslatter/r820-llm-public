#!/bin/sh
# Before the server starts, as root: an update may have replaced the NVIDIA driver while the old module is still loaded, and then
# nothing can open the card until a reboot, which would empty the RAM disk with the model. Loads the module that fits the files.
have=$(cat /sys/module/nvidia/version 2>/dev/null); want=$(modinfo -F version nvidia 2>/dev/null)
[ -n "$want" ] || { echo "no nvidia module for kernel $(uname -r)"; exit 0; }
[ "$have" = "$want" ] && [ -z "$FORCE" ] && exit 0
echo "driver module $have, files $want: loading it again"
systemctl stop nvidia-persistenced
for m in nvidia_uvm nvidia_drm nvidia_modeset nvidia; do [ -d /sys/module/$m ] && rmmod $m; done
modprobe nvidia && modprobe nvidia-uvm && modprobe nvidia-modeset
systemctl start nvidia-persistenced
systemctl restart --no-block power-tune
