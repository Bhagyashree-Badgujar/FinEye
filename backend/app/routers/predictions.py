import uuid
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.dependencies import get_current_user, get_db
from app.ml.ai_summary import generate_deterministic_ai_investigation_summary
from app.models.investigation import Investigation
from app.models.alert import Alert
from app.models.transaction import Transaction
from app.models.user import User
from app.schemas.prediction import (
    AISummaryRead,
    ModelRead,
    ModelVersionRead,
    RiskPredictionRead,
    ScoreTransactionRequest,
)
from app.services import ml_service
from app.services.investigation_service import get_investigation_with_auth


router = APIRouter(
    tags=["Risk Predictions & ML"],
)


@router.post("/transactions/{transaction_id}/score", response_model=RiskPredictionRead, status_code=status.HTTP_201_CREATED)
async def score_transaction(
    transaction_id: uuid.UUID,
    payload: ScoreTransactionRequest | None = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    model_version_id = payload.model_version_id if payload else None
    force_rescore = payload.force_rescore if payload else False
    return await ml_service.score_transaction(
        db=db,
        transaction_id=transaction_id,
        user=current_user,
        model_version_id=model_version_id,
        force_rescore=force_rescore,
    )


@router.get("/predictions/{prediction_id}", response_model=RiskPredictionRead)
async def get_prediction(
    prediction_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await ml_service.get_prediction_by_id(db=db, prediction_id=prediction_id)


@router.get("/transactions/{transaction_id}/predictions", response_model=list[RiskPredictionRead])
async def list_transaction_predictions(
    transaction_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await ml_service.list_predictions_for_transaction(db=db, transaction_id=transaction_id)


@router.get("/models", response_model=list[ModelRead])
async def list_models(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await ml_service.list_models(db=db)


@router.get("/models/{model_id}/versions", response_model=list[ModelVersionRead])
async def list_model_versions(
    model_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await ml_service.list_model_versions(db=db, model_id=model_id)


@router.get("/investigations/{investigation_id}/ai-summary", response_model=AISummaryRead)
async def get_investigation_ai_summary(
    investigation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # Verify user is authorized to inspect this investigation
    inv = await get_investigation_with_auth(db, investigation_id, current_user)

    # Load alert -> transaction -> features & predictions
    res = await db.execute(
        select(Investigation)
        .options(
            selectinload(Investigation.alert)
            .selectinload(Alert.transaction)
            .selectinload(Transaction.features),
            selectinload(Investigation.alert)
            .selectinload(Alert.risk_prediction),
        )
        .where(Investigation.id == inv.id)
    )
    loaded_inv = res.scalar_one()
    tx = loaded_inv.alert.transaction if loaded_inv.alert else None
    pred = loaded_inv.alert.risk_prediction if loaded_inv.alert else None

    tx_data = {
        "amount": str(tx.amount) if tx else "0",
        "currency": tx.currency if tx else "USD",
        "channel": tx.channel if tx else "UNKNOWN",
        "transaction_type": tx.transaction_type if tx else "UNKNOWN",
    }
    feature_data = None
    if tx and tx.features:
        feature_data = ml_service.prepare_feature_dict(tx.features)

    pred_data = None
    if pred:
        pred_data = {
            "risk_score": float(pred.risk_score),
            "risk_level": pred.risk_level,
            "prediction": pred.prediction,
        }

    return generate_deterministic_ai_investigation_summary(
        investigation_id=str(inv.id),
        transaction_data=tx_data,
        feature_data=feature_data,
        prediction_data=pred_data,
    )
