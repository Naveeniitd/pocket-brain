// Camera census: every built-in camera the phone has, and every format each one offers, as the phone itself reports it
// (AVFoundation). Written as camera-census.json into the given folder; nothing is opened or recorded, only asked.
// Used by scan v2 (WorldSense, BRAIN_WORLD_SCAN=2) so the choice of camera and format rests on the phone's own list.
import AVFoundation

enum CameraCensus {
    static func write(to folder: URL) -> [String: Any] {
        let types: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera, .builtInUltraWideCamera, .builtInTelephotoCamera,
                                                   .builtInDualCamera, .builtInDualWideCamera, .builtInTripleCamera,
                                                   .builtInTrueDepthCamera, .builtInLiDARDepthCamera]
        let found = AVCaptureDevice.DiscoverySession(deviceTypes: types, mediaType: .video, position: .unspecified).devices
        let cameras = found.map { camera($0) }
        var multi: [[String]] = []
        if AVCaptureMultiCamSession.isMultiCamSupported {
            let sets = AVCaptureDevice.DiscoverySession(deviceTypes: types, mediaType: .video, position: .unspecified).supportedMultiCamDeviceSets
            multi = sets.map { $0.map { "\($0.localizedName) (\($0.position == .front ? "front" : "back"))" }.sorted() }
        }
        let doc: [String: Any] = ["cameras": cameras, "multi_camera_supported": AVCaptureMultiCamSession.isMultiCamSupported,
                                  "cameras_that_can_run_together": multi]
        if let data = try? JSONSerialization.data(withJSONObject: doc, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: folder.appendingPathComponent("camera-census.json"))
        }
        return ["cameras": cameras.count, "formats": cameras.reduce(0) { $0 + (($1["formats"] as? [Any])?.count ?? 0) },
                "multi_camera_sets": multi.count]
    }

    private static func camera(_ d: AVCaptureDevice) -> [String: Any] {
        var out: [String: Any] = [
            "name": d.localizedName, "type": d.deviceType.rawValue, "position": d.position == .front ? "front" : "back",
            "lens_aperture_f": d.lensAperture, "minimum_focus_distance_mm": d.minimumFocusDistance,
            "constituent_cameras": d.constituentDevices.map { $0.localizedName },
            "zoom_switch_over_factors": d.virtualDeviceSwitchOverVideoZoomFactors.map { $0.doubleValue },
            "has_torch": d.hasTorch, "has_flash": d.hasFlash,
            "focus_modes": [AVCaptureDevice.FocusMode.locked, .autoFocus, .continuousAutoFocus].filter { d.isFocusModeSupported($0) }.map { $0.rawValue },
            "exposure_custom": d.isExposureModeSupported(.custom), "white_balance_locked": d.isWhiteBalanceModeSupported(.locked),
            "lens_position_settable": d.isLockingFocusWithCustomLensPositionSupported]
        out["formats"] = d.formats.map { format($0) }
        return out
    }

    private static func format(_ f: AVCaptureDevice.Format) -> [String: Any] {
        let dim = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        let sub = CMFormatDescriptionGetMediaSubType(f.formatDescription)
        let code = String(bytes: [24, 16, 8, 0].map { UInt8((sub >> $0) & 0xff) }, encoding: .ascii) ?? "\(sub)"
        let stab: [(AVCaptureVideoStabilizationMode, String)] = [(.standard, "standard"), (.cinematic, "cinematic"),
                                                                (.cinematicExtended, "cinematic_extended")]
        return [
            "size": "\(dim.width)x\(dim.height)", "pixel_format": code,
            "fps_max": f.videoSupportedFrameRateRanges.map { $0.maxFrameRate }.max() ?? 0,
            "fps_min": f.videoSupportedFrameRateRanges.map { $0.minFrameRate }.min() ?? 0,
            "field_of_view_deg": f.videoFieldOfView, "binned": f.isVideoBinned, "hdr": f.isVideoHDRSupported,
            "max_zoom": f.videoMaxZoomFactor, "iso": [f.minISO, f.maxISO],
            "exposure_s": [f.minExposureDuration.seconds, f.maxExposureDuration.seconds],
            "photo_sizes": f.supportedMaxPhotoDimensions.map { "\($0.width)x\($0.height)" },
            "high_photo_quality": f.isHighPhotoQualitySupported,
            "depth_formats": f.supportedDepthDataFormats.map { d -> String in
                let dd = CMVideoFormatDescriptionGetDimensions(d.formatDescription); return "\(dd.width)x\(dd.height)" },
            "color_spaces": f.supportedColorSpaces.map { $0.rawValue },
            "stabilization": stab.filter { f.isVideoStabilizationModeSupported($0.0) }.map { $0.1 },
            "multi_cam": f.isMultiCamSupported, "auto_focus": f.autoFocusSystem == .phaseDetection ? "phase" : f.autoFocusSystem == .contrastDetection ? "contrast" : "none"]
    }
}
