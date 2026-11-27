import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.ml.base import ModelRegistry
from app.ml.rules_engine import BaselineRiskModel
from app.models.alert import Alert
from app.models.customer import Customer
from app.models.model import Model
from app.models.model_version import ModelVersion
from app.models.risk_prediction import RiskPrediction
from app.models.transaction import Transaction
from app.models.transaction_feature import TransactionFeature
from app.models.user import User
from app.services.audit_service import log_audit_event
from app.services.feature_service import compute_transaction_features


def map_score_to_risk_level(score: float) -> str:
    if score >= 0.85:
        return "CRITICAL"
    elif score >= 0.65:
        return "HIGH"
    elif score >= 0.30:
        return "MEDIUM"
    return "LOW"


def prepare_feature_dict(tf: TransactionFeature) -> dict[str, Any]:
    return {
        "customer_transaction_count_24h": tf.customer_transaction_count_24h,
        "customer_transaction_count_7d": tf.customer_transaction_count_7d,
        "customer_average_amount_30d": float(tf.customer_average_amount_30d) if tf.customer_average_amount_30d is not None else None,
        "amount_deviation_ratio": float(tf.amount_deviation_ratio) if tf.amount_deviation_ratio is not None else None,
        "customer_amount_total_24h": float(tf.customer_amount_total_24h),
        "new_beneficiary": tf.new_beneficiary,
        "new_device": tf.new_device,
        "new_location": tf.new_location,
        "transaction_hour": tf.transaction_hour,
        "is_weekend": tf.is_weekend,
        "account_age_days": tf.account_age_days,
    }


async def get_or_load_model_instance(model_ver: ModelVersion):
    ver_id_str = str(model_ver.id)
    cached = ModelRegistry.get_model(ver_id_str)
    if cached is not None:
        return cached

    # Instantiate model according to algorithm / type
    # By default, use BaselineRiskModel or load custom artifact if specified
    model_instance = BaselineRiskModel(threshold=0.65)
    try:
        model_instance.load(model_ver.artifact_path)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Unable to load ML artifact for model version {model_ver.version}: {str(e)}",
        )

    ModelRegistry.register_model(ver_id_str, model_instance)
    return model_instance


async def score_transaction(
    db: AsyncSession,
    transaction_id: uuid.UUID,
    user: User,
    model_version_id: uuid.UUID | None = None,
    force_rescore: bool = False,
) -> RiskPrediction:
    # 1. Fetch transaction with features & customer
    tx_res = await db.execute(
        select(Transaction)
        .options(
            selectinload(Transaction.features),
            selectinload(Transaction.customer),
        )
        .where(Transaction.id == transaction_id)
    )
    tx = tx_res.scalar_one_or_none()
    if tx is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transaction {transaction_id} not found",
        )

    # If features missing, generate them now
    if tx.features is None:
        await compute_transaction_features(db, tx, tx.customer)
        await db.refresh(tx)

    # 2. Select model version
    if model_version_id:
        mv_res = await db.execute(
            select(ModelVersion).where(ModelVersion.id == model_version_id)
        )
        model_ver = mv_res.scalar_one_or_none()
        if model_ver is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model version {model_version_id} not found",
            )
    else:
        # Find active model version
        mv_res = await db.execute(
            select(ModelVersion).where(ModelVersion.is_active == True).limit(1)
        )
        model_ver = mv_res.scalar_one_or_none()
        if model_ver is None:
            # If no version explicitly marked active, check for any version or create a default active one
            any_ver = await db.execute(select(ModelVersion).limit(1))
            model_ver = any_ver.scalar_one_or_none()
            if model_ver is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="No trained ML model version is currently registered or active",
                )

    # 3. Check existing prediction for (transaction_id, model_version_id) to respect unique constraint
    existing_pred_res = await db.execute(
        select(RiskPrediction).where(
            RiskPrediction.transaction_id == tx.id,
            RiskPrediction.model_version_id == model_ver.id,
        )
    )
    existing_pred = existing_pred_res.scalar_one_or_none()

    if existing_pred and not force_rescore:
        return existing_pred

    # 4. Execute ML Inference
    feature_dict = prepare_feature_dict(tx.features)
    model_instance = await get_or_load_model_instance(model_ver)

    score_val, pred_label, explanation_dict = model_instance.predict_risk(feature_dict)
    risk_score_dec = Decimal(str(score_val))
    risk_level = map_score_to_risk_level(score_val)
    threshold_dec = Decimal("0.65000")

    if existing_pred and force_rescore:
        pred_record = existing_pred
        pred_record.risk_score = risk_score_dec
        pred_record.risk_level = risk_level
        pred_record.prediction = pred_label
        pred_record.threshold_used = threshold_dec
        pred_record.prediction_timestamp = datetime.utcnow()
        pred_record.explanation = explanation_dict
    else:
        pred_record = RiskPrediction(
            transaction_id=tx.id,
            model_version_id=model_ver.id,
            risk_score=risk_score_dec,
            risk_level=risk_level,
            prediction=pred_label,
            threshold_used=threshold_dec,
            prediction_timestamp=datetime.utcnow(),
            explanation=explanation_dict,
        )
        db.add(pred_record)
        await db.flush()

    # 5. Threshold-based Alert generation
    if score_val >= float(threshold_dec):
        alert_check = await db.execute(
            select(Alert).where(Alert.transaction_id == tx.id)
        )
        if alert_check.scalar_one_or_none() is None:
            new_alert = Alert(
                transaction_id=tx.id,
                risk_prediction_id=pred_record.id,
                severity=risk_level,
                status="OPEN",
                title=f"Automated Risk Alert: {risk_level} ({score_val:.2f})",
                description=f"Transaction {tx.transaction_reference} flagged by model {model_ver.version}. Top factors: {len(explanation_dict.get('risk_drivers', []))} drivers identified.",
            )
            db.add(new_alert)

    # 6. Audit log
    await log_audit_event(
        db=db,
        user_id=user.id,
        action="SCORE_TRANSACTION",
        resource_type="risk_prediction",
        resource_id=pred_record.id,
        details={
            "transaction_id": str(tx.id),
            "model_version_id": str(model_ver.id),
            "risk_score": str(risk_score_dec),
            "risk_level": risk_level,
            "prediction": pred_label,
        },
    )

    await db.commit()
    await db.refresh(pred_record)
    return pred_record


async def get_prediction_by_id(
    db: AsyncSession,
    prediction_id: uuid.UUID,
) -> RiskPrediction:
    res = await db.execute(
        select(RiskPrediction).where(RiskPrediction.id == prediction_id)
    )
    pred = res.scalar_one_or_none()
    if pred is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Risk prediction not found",
        )
    return pred


async def list_predictions_for_transaction(
    db: AsyncSession,
    transaction_id: uuid.UUID,
) -> list[RiskPrediction]:
    res = await db.execute(
        select(RiskPrediction)
        .where(RiskPrediction.transaction_id == transaction_id)
        .order_by(RiskPrediction.prediction_timestamp.desc())
    )
    return list(res.scalars().all())


async def list_models(db: AsyncSession) -> list[Model]:
    res = await db.execute(select(Model).order_by(Model.name))
    return list(res.scalars().all())


async def list_model_versions(db: AsyncSession, model_id: uuid.UUID) -> list[ModelVersion]:
    res = await db.execute(
        select(ModelVersion)
        .where(ModelVersion.model_id == model_id)
        .order_by(ModelVersion.created_at.desc())
    )
    return list(res.scalars().all())
