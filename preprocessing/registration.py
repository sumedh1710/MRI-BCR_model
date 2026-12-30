"""Optionally align ADC to T2W with a rigid mutual-information transform."""

import SimpleITK as sitk


def register(fixed, moving):
    initial = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    method = sitk.ImageRegistrationMethod()
    method.SetInitialTransform(initial, inPlace=False)
    method.SetMetricAsMattesMutualInformation(32)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetShrinkFactorsPerLevel([2, 1])
    method.SetSmoothingSigmasPerLevel([1, 0])
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 0.001, 150)
    method.SetOptimizerScalesFromPhysicalShift()
    transform = method.Execute(fixed, moving)
    return sitk.Resample(
        moving, fixed, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32
    )
