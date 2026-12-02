// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use dp2_core::PciAddress;
use tracing::info;

#[cfg(target_os = "linux")]
use crate::pass::Pipeline;
use crate::{GpuError, MemoryPurpose};

/// A Vulkan device with one compute queue.
pub struct GpuContext {
    device: Arc<VulkanDevice>,
    // Vulkan requires submissions to a queue to be externally synchronised.
    queue: Mutex<vk::Queue>,
    queue_family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    name: String,
    driver_version: u32,
    hardware: bool,
    pci_address: Option<PciAddress>,
    /// The functions that import DMA-BUFs, when the device can.
    external_memory: Option<ash::khr::external_memory_fd::Device>,
    /// The functions that export memory as DMA-BUFs, when the device can.
    dma_buf_export: Option<ash::khr::external_memory_fd::Device>,
    /// The functions that export fences as `sync_file`s, when the device can.
    fence_fd: Option<ash::khr::external_fence_fd::Device>,
    #[cfg(target_os = "linux")]
    pub(crate) output_pipeline: Mutex<Option<Arc<Pipeline>>>,
}

pub(crate) struct VulkanDevice {
    // The loader library must stay loaded while the instance exists.
    _entry: ash::Entry,
    instance: ash::Instance,
    pub(crate) handle: ash::Device,
}

/// A device that [`open_device`] opened, and what dp2 needs to know about it.
struct OpenedDevice {
    device: ash::Device,
    queue_family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    name: String,
    driver_version: u32,
    hardware: bool,
    pci_address: Option<PciAddress>,
    external: ExternalSupport,
}

/// What the device can share with other processes.
#[derive(Clone, Copy)]
struct ExternalSupport {
    /// Whether the device can import a DMA-BUF as a storage buffer.
    dma_buf_import: bool,
    /// Whether the device can export a storage buffer's memory as a DMA-BUF.
    dma_buf_export: bool,
    /// Whether the device can export fences as `sync_file`s.
    fence_fd: bool,
}

impl GpuContext {
    /// Loads Vulkan and opens the best device that can run compute shaders:
    /// a discrete GPU, then an integrated GPU, then a virtual one, then a
    /// CPU implementation such as lavapipe. Passes share the context.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Loader`] if the Vulkan library cannot be loaded,
    /// [`GpuError::NoComputeDevice`] if no device has a compute queue, and
    /// [`GpuError::Vulkan`] if a Vulkan call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::GpuContext;
    ///
    /// let context = GpuContext::new()?;
    /// println!("computing on {}", context.device_name());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    pub fn new() -> Result<Arc<Self>, GpuError> {
        // SAFETY: loading the loader runs its initialisation code. dp2 loads
        // it only here, so no other code initialises it at the same time.
        let entry = unsafe { ash::Entry::load()? };
        let application = vk::ApplicationInfo::default()
            .application_name(c"dp2")
            .api_version(vk::API_VERSION_1_2);
        let instance_info = vk::InstanceCreateInfo::default().application_info(&application);
        // SAFETY: the create info and the application info outlive the call.
        let instance = unsafe { entry.create_instance(&instance_info, None)? };

        match open_device(&instance) {
            Ok(opened) => {
                // SAFETY: the device was created with one queue in this family.
                let queue = unsafe { opened.device.get_device_queue(opened.queue_family, 0) };
                let external_memory = opened
                    .external
                    .dma_buf_import
                    .then(|| ash::khr::external_memory_fd::Device::new(&instance, &opened.device));
                let dma_buf_export = opened
                    .external
                    .dma_buf_export
                    .then(|| ash::khr::external_memory_fd::Device::new(&instance, &opened.device));
                let fence_fd = opened
                    .external
                    .fence_fd
                    .then(|| ash::khr::external_fence_fd::Device::new(&instance, &opened.device));
                info!(
                    device = %opened.name,
                    pci_address = opened.pci_address.map(|address| address.to_string()),
                    dma_buf = opened.external.dma_buf_import,
                    dma_buf_export = opened.external.dma_buf_export,
                    fence_fd = opened.external.fence_fd,
                    "opened a Vulkan compute device"
                );
                Ok(Arc::new(Self {
                    device: Arc::new(VulkanDevice {
                        _entry: entry,
                        instance,
                        handle: opened.device,
                    }),
                    queue: Mutex::new(queue),
                    queue_family: opened.queue_family,
                    memory: opened.memory,
                    name: opened.name,
                    driver_version: opened.driver_version,
                    hardware: opened.hardware,
                    pci_address: opened.pci_address,
                    external_memory,
                    dma_buf_export,
                    fence_fd,
                    #[cfg(target_os = "linux")]
                    output_pipeline: Mutex::default(),
                }))
            }
            Err(err) => {
                // SAFETY: nothing was created from the instance.
                unsafe { instance.destroy_instance(None) };
                Err(err)
            }
        }
    }

    /// The name that the driver reports for the device.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::GpuContext;
    ///
    /// let context = GpuContext::new()?;
    /// assert!(!context.device_name().is_empty());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// The driver's version number, in the vendor's own encoding. A new
    /// driver gives a new number.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::GpuContext;
    ///
    /// let context = GpuContext::new()?;
    /// println!("driver version {:#x}", context.driver_version());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub const fn driver_version(&self) -> u32 {
        self.driver_version
    }

    /// Whether the device is a GPU, not a CPU implementation such as
    /// lavapipe. On a machine without a GPU, dp2 uses its CPU code, as
    /// `docs/gpu-frame-path.md` decides.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::GpuContext;
    ///
    /// let context = GpuContext::new()?;
    /// println!("hardware: {}", context.is_hardware());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub const fn is_hardware(&self) -> bool {
        self.hardware
    }

    /// The device's PCI address, or `None` when the driver does not report
    /// one through `VK_EXT_pci_bus_info`, as CPU implementations do not.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::GpuContext;
    ///
    /// let context = GpuContext::new()?;
    /// if let Some(address) = context.pci_address() {
    ///     println!("the GPU is at {address}");
    /// }
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub const fn pci_address(&self) -> Option<PciAddress> {
        self.pci_address
    }

    pub(crate) fn device(&self) -> &ash::Device {
        &self.device.handle
    }

    pub(crate) const fn device_owner(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    /// The functions that import DMA-BUFs, or `None` when the device lacks
    /// `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf` or
    /// `VK_EXT_queue_family_foreign`, or cannot import a DMA-BUF as a storage
    /// buffer.
    pub(crate) const fn external_memory(&self) -> Option<&ash::khr::external_memory_fd::Device> {
        self.external_memory.as_ref()
    }

    /// Submits `submits` to the queue, signalling `fence` when they finish.
    ///
    /// # Safety
    ///
    /// The command buffers must be fully recorded, refer only to live
    /// objects, and not be pending, and `fence` must be unsignalled.
    pub(crate) unsafe fn submit(
        &self,
        submits: &[vk::SubmitInfo<'_>],
        fence: vk::Fence,
    ) -> Result<(), vk::Result> {
        let queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the lock keeps other submissions out, and the caller
        // guarantees the rest.
        unsafe { self.device().queue_submit(*queue, submits, fence) }
    }

    /// Waits until the queue has finished all submitted work.
    pub(crate) fn wait_idle(&self) -> Result<(), vk::Result> {
        let queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the lock keeps submissions out while waiting.
        unsafe { self.device().queue_wait_idle(*queue) }
    }

    /// Whether the device can export a storage buffer's memory as a DMA-BUF,
    /// which output buffers need to receive the GPU's writes without a copy.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::GpuContext;
    ///
    /// let context = GpuContext::new()?;
    /// println!("DMA-BUF export: {}", context.can_export_dma_buf());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub const fn can_export_dma_buf(&self) -> bool {
        self.dma_buf_export.is_some()
    }

    /// Whether the device can export fences as `sync_file`s with
    /// `VK_KHR_external_fence_fd`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::GpuContext;
    ///
    /// let context = GpuContext::new()?;
    /// println!("fence export: {}", context.can_export_fences());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub const fn can_export_fences(&self) -> bool {
        self.fence_fd.is_some()
    }

    /// The functions that export memory as DMA-BUFs, or `None` when the
    /// device cannot export a storage buffer's memory as one.
    #[cfg(target_os = "linux")]
    pub(crate) const fn dma_buf_export(&self) -> Option<&ash::khr::external_memory_fd::Device> {
        self.dma_buf_export.as_ref()
    }

    /// The functions that export fences as `sync_file`s, or `None` when the
    /// device lacks `VK_KHR_external_fence_fd`.
    #[cfg(target_os = "linux")]
    pub(crate) const fn fence_fd(&self) -> Option<&ash::khr::external_fence_fd::Device> {
        self.fence_fd.as_ref()
    }

    pub(crate) const fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// The index of a memory type that `requirements` allows and that has
    /// all of `flags`.
    pub(crate) fn memory_type(
        &self,
        requirements: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
        purpose: MemoryPurpose,
    ) -> Result<u32, GpuError> {
        let count = self.memory.memory_type_count as usize;
        self.memory.memory_types[..count]
            .iter()
            .zip(0_u32..)
            .find(|(memory_type, index)| {
                requirements.memory_type_bits & (1 << index) != 0
                    && memory_type.property_flags.contains(flags)
            })
            .map(|(_, index)| index)
            .ok_or(GpuError::NoMemoryType { purpose })
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // SAFETY: each object created from the device keeps it alive until
        // the object is destroyed.
        unsafe {
            let _ = self.handle.device_wait_idle();
            self.handle.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// How much `device_type` is preferred. Lower is better.
fn rank(device_type: vk::PhysicalDeviceType) -> u8 {
    match device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 3,
        _ => 4,
    }
}

/// Whether the device can import a DMA-BUF as a storage buffer, as
/// `vkGetPhysicalDeviceExternalBufferProperties` reports it.
/// How a buffer with exported memory is used: passes write it and read it,
/// and copies go into it and out of it.
pub(crate) fn exported_buffer_usage() -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC
}

/// Whether `physical` can export a storage buffer's memory as a DMA-BUF.
fn exports_dma_buf_storage(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(exported_buffer_usage())
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut properties = vk::ExternalBufferProperties::default();
    // SAFETY: `physical` came from this instance, and the structures outlive
    // the call.
    unsafe {
        instance.get_physical_device_external_buffer_properties(physical, &info, &mut properties);
    }
    properties
        .external_memory_properties
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
}

fn imports_dma_buf_storage(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut properties = vk::ExternalBufferProperties::default();
    // SAFETY: `physical` came from this instance, and the structures outlive
    // the call.
    unsafe {
        instance.get_physical_device_external_buffer_properties(physical, &info, &mut properties);
    }
    let memory = properties.external_memory_properties;
    memory
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        && memory
            .compatible_handle_types
            .contains(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
}

fn open_device(instance: &ash::Instance) -> Result<OpenedDevice, GpuError> {
    // SAFETY: the instance is valid for the duration of these queries.
    let physical_devices = unsafe { instance.enumerate_physical_devices()? };
    let (physical, queue_family, properties) = physical_devices
        .into_iter()
        .filter_map(|physical| {
            // SAFETY: `physical` came from this instance.
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            let family = families
                .iter()
                .zip(0_u32..)
                .find(|(family, _)| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .map(|(_, index)| index)?;
            // SAFETY: `physical` came from this instance.
            let properties = unsafe { instance.get_physical_device_properties(physical) };
            Some((physical, family, properties))
        })
        .min_by_key(|(_, _, properties)| rank(properties.device_type))
        .ok_or(GpuError::NoComputeDevice)?;

    let name = properties.device_name_as_c_str().map_or_else(
        |_| String::from("unknown device"),
        |name| name.to_string_lossy().into_owned(),
    );

    // SAFETY: `physical` came from this instance.
    let available = unsafe { instance.enumerate_device_extension_properties(physical)? };
    let dma_buf_extensions = [
        ash::khr::external_memory_fd::NAME,
        ash::ext::external_memory_dma_buf::NAME,
        ash::ext::queue_family_foreign::NAME,
    ];
    let dma_buf_available = dma_buf_extensions.iter().all(|wanted| {
        available
            .iter()
            .any(|extension| extension.extension_name_as_c_str() == Ok(*wanted))
    });
    let dma_buf = dma_buf_available && imports_dma_buf_storage(instance, physical);
    let dma_buf_export = dma_buf_available && exports_dma_buf_storage(instance, physical);
    let pci_address = available
        .iter()
        .any(|extension| extension.extension_name_as_c_str() == Ok(ash::ext::pci_bus_info::NAME))
        .then(|| pci_address(instance, physical))
        .flatten();
    // SAFETY: `physical` came from this instance.
    let supported = unsafe { instance.get_physical_device_features(physical) };
    let features = vk::PhysicalDeviceFeatures::default()
        .robust_buffer_access(supported.robust_buffer_access == vk::TRUE);
    let has = |wanted: &std::ffi::CStr| {
        available
            .iter()
            .any(|extension| extension.extension_name_as_c_str() == Ok(wanted))
    };
    let fence_fd = has(ash::khr::external_fence_fd::NAME);
    let mut extensions: Vec<*const std::ffi::c_char> = Vec::new();
    if dma_buf || dma_buf_export {
        extensions.extend(dma_buf_extensions.iter().map(|name| name.as_ptr()));
    }
    if fence_fd {
        extensions.push(ash::khr::external_fence_fd::NAME.as_ptr());
    }

    let priorities = [1.0];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(&priorities)];
    let device_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&extensions)
        .enabled_features(&features);
    // SAFETY: `physical` came from this instance, and the create infos
    // outlive the call.
    let device = unsafe { instance.create_device(physical, &device_info, None)? };
    // SAFETY: `physical` came from this instance.
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let hardware = properties.device_type != vk::PhysicalDeviceType::CPU;
    Ok(OpenedDevice {
        device,
        queue_family,
        memory,
        name,
        driver_version: properties.driver_version,
        hardware,
        pci_address,
        external: ExternalSupport {
            dma_buf_import: dma_buf,
            dma_buf_export,
            fence_fd,
        },
    })
}

/// The PCI address of `physical`, which supports `VK_EXT_pci_bus_info`, or
/// `None` when the driver reports numbers outside PCI's ranges.
fn pci_address(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Option<PciAddress> {
    let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
    // SAFETY: `physical` came from this instance and supports the extension,
    // and the structures outlive the call.
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    Some(PciAddress {
        domain: pci.pci_domain,
        bus: u8::try_from(pci.pci_bus).ok()?,
        device: u8::try_from(pci.pci_device).ok()?,
        function: u8::try_from(pci.pci_function).ok()?,
    })
}
