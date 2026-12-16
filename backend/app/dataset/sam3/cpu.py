"""SAM3 point prompt submodules only. CPU adaptation of the tested exploration loader."""
import ast
import sys
import types
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import v2
from PIL import Image

def load_code(src):
    # Do not expose compatibility modules to other consumers of the annotation server.
    transient = ('timm', 'timm.layers', 'einops')
    old={name:sys.modules.get(name) for name in transient}
    try:
        return _load_code(src)
    finally:
        for name,original in old.items():
            if original is not None:
                sys.modules[name]=original
            elif getattr(sys.modules.get(name),'__file__',None) is None:
                sys.modules.pop(name,None)

def _load_code(src):
    # Local namespace only. Avoid the full toolkit's video/text builders and downloads.
    pkg=types.ModuleType("sam3")
    pkg.__path__=[str(src/"sam3")]
    sys.modules["sam3"]=pkg
    try:
        from timm.layers import DropPath
    except ImportError:
        layers=types.ModuleType("timm.layers")
        class EvalDropPath(nn.Identity):
            def forward(self,x):
                assert not self.training
                return x
        layers.DropPath=EvalDropPath
        layers.trunc_normal_=nn.init.trunc_normal_
        sys.modules["timm"]=types.ModuleType("timm")
        sys.modules["timm"].layers=layers
        sys.modules["timm.layers"]=layers
    try:
        import einops
    except ImportError:
        # The exact tensor operations required by the three patterns in sam/rope.py.
        e=types.ModuleType("einops")
        def rearrange(x,pat,**kw):
            if pat=="... (d r) -> ... d r" and kw.get("r")==2:return x.unflatten(-1,(-1,2))
            if pat=="... d r -> ... (d r)":return x.flatten(-2)
            raise NotImplementedError(pat)
        def repeat(x,pat,**kw):
            if pat=="... n -> ... (n r)" and kw.get("r")==2:return x.repeat_interleave(2,-1)
            raise NotImplementedError(pat)
        e.rearrange,e.repeat=rearrange,repeat
        sys.modules["einops"]=e
    from sam3.model import vitdet
    from sam3.model.necks import Sam3DualViTDetNeck
    from sam3.sam import PromptEncoder,MaskDecoder,TwoWayTransformer
    # Use unfused linear + activation in FP32. The vendor fused helper hard-casts to BF16.
    vitdet.addmm_act=lambda act,linear,x:(act() if isinstance(act,type) else act)(linear(x))
    builder=src/"sam3"/"model_builder.py"
    body=ast.parse(builder.read_text(encoding="utf8")).body
    make=next(node for node in body if isinstance(node,ast.FunctionDef) and node.name=="_create_vit_backbone")
    env={"ViT":vitdet.ViT}
    exec(compile(ast.Module(body=[make],type_ignores=[]),str(builder),"exec"),env)
    trunk=env["_create_vit_backbone"]()
    net=Sam3DualViTDetNeck(trunk=trunk,position_encoding=nn.Identity(),d_model=256,scale_factors=[4.,2.,1.,.5],add_sam2_neck=True)
    enc=PromptEncoder(embed_dim=256,image_embedding_size=(72,72),input_image_size=(1008,1008),mask_in_chans=16)
    dec=MaskDecoder(num_multimask_outputs=3,transformer=TwoWayTransformer(
        depth=2,embedding_dim=256,mlp_dim=2048,num_heads=8),transformer_dim=256,
        iou_head_depth=3,iou_head_hidden_dim=256,use_high_res_features=True,
        iou_prediction_use_sigmoid=True,pred_obj_scores=True,pred_obj_scores_mlp=True,
        use_multimask_token_for_obj_ptr=True,dynamic_multimask_via_stability=True,
        dynamic_multimask_stability_delta=.05,dynamic_multimask_stability_thresh=.98)
    return net.eval(),enc.eval(),dec.eval()

def build(SAM):
    torch.set_num_threads(6)
    net,enc,dec=load_code(SAM)
    sd=torch.load(str(SAM/'sam3.pt'),weights_only=True,map_location='cpu',mmap=True)
    for mod,prefix in [(net,'detector.backbone.vision_backbone.'),(enc,'tracker.sam_prompt_encoder.'),(dec,'tracker.sam_mask_decoder.')]:
        weights={k[len(prefix):]:v for k,v in sd.items() if k.startswith(prefix)}
        mod.load_state_dict(weights,strict=True)

    return net,enc,dec,sd['tracker.no_mem_embed'].reshape(1,256,1,1).float().clone()

