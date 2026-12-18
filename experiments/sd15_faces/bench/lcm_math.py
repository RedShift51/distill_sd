"""Latent Consistency Distillation maths for LoRA (CFG-augmented PF-ODE, no separate target network).

Faithful port of diffusers v0.31.0 examples/consistency_distillation/train_lcm_distill_lora_sd_wds.py (steps 2-10 of its training loop),
with ONE structural difference: the frozen teacher is the SAME unet with its LoRA adapter disabled (peft `disable_adapter()`), so no second
copy of the UNet is kept in memory. The maths is identical because the base weights are frozen and the adapter starts at zero.
The "target" of the consistency loss is the current student, evaluated without gradient (as in the reference).
"""
import numpy as np
import torch
import torch.nn.functional as F


def append_dims(x, target_dims):
    return x[(...,) + (None,) * (target_dims - x.ndim)]


def scalings_for_boundary_conditions(timestep, sigma_data=0.5, timestep_scaling=10.0):
    s = timestep_scaling * timestep
    return sigma_data ** 2 / (s ** 2 + sigma_data ** 2), s / (s ** 2 + sigma_data ** 2) ** 0.5


def extract_into_tensor(a, t, x_shape):
    return a.gather(-1, t).reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


def pred_x0_eps(eps, t, x_t, alphas, sigmas):
    """epsilon-prediction models only (SD 1.5)."""
    a, s = extract_into_tensor(alphas, t, x_t.shape), extract_into_tensor(sigmas, t, x_t.shape)
    return (x_t - s * eps) / a


class DDIMSolver:
    def __init__(self, alphas_cumprod: np.ndarray, timesteps: int = 1000, ddim_timesteps: int = 50):
        ratio = timesteps // ddim_timesteps
        self.ddim_timesteps = (np.arange(1, ddim_timesteps + 1) * ratio).round().astype(np.int64) - 1
        self.ddim_alpha_cumprods = alphas_cumprod[self.ddim_timesteps]
        self.ddim_alpha_cumprods_prev = np.asarray([alphas_cumprod[0]] + alphas_cumprod[self.ddim_timesteps[:-1]].tolist())
        self.ddim_timesteps = torch.from_numpy(self.ddim_timesteps).long()
        self.ddim_alpha_cumprods = torch.from_numpy(self.ddim_alpha_cumprods)
        self.ddim_alpha_cumprods_prev = torch.from_numpy(self.ddim_alpha_cumprods_prev)

    def to(self, device):
        self.ddim_timesteps = self.ddim_timesteps.to(device)
        self.ddim_alpha_cumprods = self.ddim_alpha_cumprods.to(device)
        self.ddim_alpha_cumprods_prev = self.ddim_alpha_cumprods_prev.to(device)
        return self

    def ddim_step(self, pred_x0, pred_noise, index):
        prev = extract_into_tensor(self.ddim_alpha_cumprods_prev, index, pred_x0.shape)
        # the alpha tables are float64 (built from python lists); keep the model dtype (the reference does `x_prev.float()` for the same reason)
        return (prev.sqrt() * pred_x0 + (1.0 - prev).sqrt() * pred_noise).to(pred_x0.dtype)


def lcm_lora_loss(unet, latents, prompt_embeds, uncond_embeds, solver, alphas, sigmas, *, w_min=5.0, w_max=15.0, num_ddim=50,
                  timestep_scaling=10.0, loss_type="l2", huber_c=0.001, generator=None, amp_dtype=torch.bfloat16, num_train_timesteps=1000):
    """One LCD loss. `unet` is a peft model whose adapter is the trainable student. latents: scaled clean latents [B,4,h,w] (float32)."""
    dev = latents.device
    bsz = latents.shape[0]
    # 2. random start timestep from the DDIM grid; the target is one solver step (skip k) earlier
    topk = num_train_timesteps // num_ddim
    index = torch.randint(0, num_ddim, (bsz,), device=dev, generator=generator).long()
    start_t = solver.ddim_timesteps[index]
    end_t = torch.clamp(start_t - topk, min=0)
    # 3. boundary scalings
    c_skip_s, c_out_s = [append_dims(x, latents.ndim) for x in scalings_for_boundary_conditions(start_t, timestep_scaling=timestep_scaling)]
    c_skip, c_out = [append_dims(x, latents.ndim) for x in scalings_for_boundary_conditions(end_t, timestep_scaling=timestep_scaling)]
    # 4. forward-diffuse to z_{t_{n+k}}
    noise = torch.randn(latents.shape, device=dev, dtype=latents.dtype, generator=generator)
    a_s, s_s = extract_into_tensor(alphas, start_t, latents.shape), extract_into_tensor(sigmas, start_t, latents.shape)
    z = a_s * latents + s_s * noise
    # 5. guidance w ~ U[w_min, w_max] (LCM-paper CFG form: cond + w * (cond - uncond))
    w = ((w_max - w_min) * torch.rand((bsz,), device=dev, generator=generator) + w_min).reshape(bsz, 1, 1, 1).to(latents.dtype)
    # 7. online student prediction at (z, start_t)
    with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
        eps_student = unet(z, start_t, encoder_hidden_states=prompt_embeds).sample
    model_pred = c_skip_s * z + c_out_s * pred_x0_eps(eps_student.float(), start_t, z, alphas, sigmas)
    with torch.no_grad():
        # 8. teacher (adapter disabled): cond + uncond in one batch, CFG, one DDIM step
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32), unet.disable_adapter():
            both = unet(torch.cat([z, z]), torch.cat([start_t, start_t]), encoder_hidden_states=torch.cat([prompt_embeds, uncond_embeds])).sample
        eps_c, eps_u = both.float().chunk(2)
        x0_c, x0_u = pred_x0_eps(eps_c, start_t, z, alphas, sigmas), pred_x0_eps(eps_u, start_t, z, alphas, sigmas)
        pred_x0 = x0_c + w * (x0_c - x0_u)
        pred_eps = eps_c + w * (eps_c - eps_u)
        x_prev = solver.ddim_step(pred_x0, pred_eps, index)
        # 9. target = current student (no grad) at (x_prev, end_t)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            eps_target = unet(x_prev, end_t, encoder_hidden_states=prompt_embeds).sample
        target = c_skip * x_prev + c_out * pred_x0_eps(eps_target.float(), end_t, x_prev, alphas, sigmas)
    # 10. loss
    if loss_type == "l2":
        return F.mse_loss(model_pred.float(), target.float(), reduction="mean")
    return torch.mean(torch.sqrt((model_pred.float() - target.float()) ** 2 + huber_c ** 2) - huber_c)
