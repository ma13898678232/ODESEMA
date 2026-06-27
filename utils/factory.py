def get_model(model_name, args):
    name = model_name.lower()
    if name == "simplecil":
        from models.simplecil import Learner
    elif name == "aper_ssf":
        from models.aper_ssf import Learner
    elif name == "aper_adapter":
        from models.aper_adapter import Learner
    elif name == "dualprompt":
        from models.dualprompt import Learner
    elif name == "coda_prompt":
        from models.coda_prompt import Learner
    elif name == "finetune":
        from models.finetune import Learner
    elif name == "icarl":
        from models.icarl import Learner
    elif name == "der":
        from models.der import Learner
    elif name == "l2p":
        from models.l2p import Learner
    elif name == "sema":
        from models.sema import Learner
    else:
        assert 0
    return Learner(args)